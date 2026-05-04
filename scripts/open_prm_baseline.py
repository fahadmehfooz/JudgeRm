"""K4b — Open PRM baseline comparison.

Runs a published open-weights step-level PRM on the same held-out
trajectories we evaluate our PRM on, then compares AUC / Brier / ECE.
This is the apples-to-apples open-PRM baseline reviewers will demand
("why is YOUR judge-distilled PRM better than existing open PRMs?").

Supported baselines (choose one via --baseline):

  - **math-shepherd-mistral**: `peiyi9979/math-shepherd-mistral-7b-prm`.
    Native step-level PRM, trained via Math-Shepherd MC-rollout supervision.
    Directly compares our method (same supervision recipe).
  - **rlhflow-llama3-mistral-data**: `RLHFlow/Llama3.1-8B-PRM-Mistral-Data`.
    Step-level PRM trained on the Mistral-data mix.
  - **qwen-math-prm**: `Qwen/Qwen2.5-Math-7B-PRM800K`. PRM800K-supervised.

All of these use the "+\+" / "+\-" score-token scheme: you feed the
prompt + reasoning-so-far + "\n" and read the logit probability of the
positive score token. We compute that per step and treat it as the PRM's
P(step_correct) in [0, 1].

Usage:
    python scripts/open_prm_baseline.py \\
        --trajectories data/raw/gsm8k_r1_10k.parquet \\
        --baseline math-shepherd-mistral \\
        --limit-traj 500 \\
        --output experiments/open_prm_math_shepherd.csv

Runs on CUDA if available, else MPS fp16. Math-Shepherd-Mistral-7B is
~14 GB fp16 — likely too big for T4 (16 GB). Use MPS on a 16+ GB Mac
or Colab A100.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


BASELINES = {
    "math-shepherd-mistral": {
        "model": "peiyi9979/math-shepherd-mistral-7b-prm",
        "good_token": "+",
        "bad_token": "-",
        "step_tag": "ки",  # Math-Shepherd's step-separator token
        "dtype": "bfloat16",
        "prompt_style": "math_shepherd",
    },
    "rlhflow-llama3-mistral-data": {
        "model": "RLHFlow/Llama3.1-8B-PRM-Mistral-Data",
        "good_token": "+",
        "bad_token": "-",
        "step_tag": "\n\n",
        "dtype": "bfloat16",
        "prompt_style": "rlhflow",
    },
    "qwen-math-prm": {
        "model": "Qwen/Qwen2.5-Math-7B-PRM800K",
        "good_token": "<+>",
        "bad_token": "<->",
        "step_tag": "\n\n",
        "dtype": "bfloat16",
        "prompt_style": "qwen_math",
    },
}


def _make_math_shepherd_text(problem: str, steps: list[str], step_tag: str) -> str:
    """Math-Shepherd format:
        <question>\nStep 1: <s1> ки\nStep 2: <s2> ки\n...
    Score token is predicted at each 'ки' position.
    """
    lines = [problem.strip()]
    for i, s in enumerate(steps, start=1):
        lines.append(f"Step {i}: {s.strip()} {step_tag}")
    return "\n".join(lines)


def _make_rlhflow_text(problem: str, steps: list[str], _tag: str) -> str:
    """RLHFlow format: plain concatenation with \\n\\n between steps."""
    joined = "\n\n".join(s.strip() for s in steps)
    return f"{problem.strip()}\n\n{joined}"


PROMPT_FNS = {
    "math_shepherd": _make_math_shepherd_text,
    "rlhflow": _make_rlhflow_text,
    "qwen_math": _make_rlhflow_text,
}


def _find_step_boundary_positions(
    tokenizer,
    text: str,
    steps: list[str],
    step_tag: str,
    prompt_style: str,
) -> list[int]:
    """Find token positions where the PRM predicts its +/- score.

    For Math-Shepherd: the token *after* each 'ки' tag is where the score
    is predicted (but actually the step-tag token position itself carries
    the score in the original paper). We use the position of the 'ки' /
    step_tag token in the tokenized sequence.

    For other formats: we approximate by finding the last token of each step.
    """
    enc = tokenizer(text, return_tensors="pt", return_offsets_mapping=True,
                    truncation=True, max_length=8192)
    offsets = enc["offset_mapping"][0].tolist()

    # Accumulate char positions for end of each step in the assembled text
    char_ends = []
    if prompt_style == "math_shepherd":
        cursor = 0
        lines = text.split("\n")
        # problem line first
        cursor = len(lines[0]) + 1
        for i, s in enumerate(steps):
            line = f"Step {i+1}: {s.strip()} {step_tag}"
            cursor += len(line) + 1
            # position of step_tag end in text
            tag_end_char = cursor - 1 - 0  # end of "\n"
            char_ends.append(tag_end_char)
    else:
        cursor = len(text.split("\n\n")[0]) + 2  # "problem\n\n"
        for s in steps[:-1]:
            cursor += len(s.strip())
            char_ends.append(cursor)
            cursor += 2  # "\n\n"
        cursor += len(steps[-1].strip())
        char_ends.append(cursor)

    # Map char_ends to token indices
    indices = []
    j = 0
    for end in char_ends:
        while j + 1 < len(offsets) and offsets[j + 1][0] < end:
            j += 1
        indices.append(j)
    return enc["input_ids"][0].tolist(), indices


def _prm_score_per_step(
    model,
    tokenizer,
    device,
    text: str,
    steps: list[str],
    good_token_id: int,
    bad_token_id: int,
    step_tag: str,
    prompt_style: str,
) -> np.ndarray:
    """Return an array of P(correct) scores, one per step."""
    import torch

    input_ids, step_token_indices = _find_step_boundary_positions(
        tokenizer, text, steps, step_tag, prompt_style,
    )
    if not step_token_indices:
        return np.array([])

    x = torch.tensor([input_ids], device=device)
    with torch.no_grad():
        logits = model(x).logits[0]  # (seq_len, vocab)
    # Score at the token BEFORE the step_tag — i.e. the "ки" token position
    # itself has the logits for the next token, which is '+' or '-'.
    scores = []
    for tok_idx in step_token_indices:
        row = logits[tok_idx]
        good = row[good_token_id]
        bad = row[bad_token_id]
        # Softmax over just the two score tokens; approximates the PRM's
        # probability. This is the standard eval for Math-Shepherd-style PRMs.
        pair = torch.stack([good, bad])
        p_good = torch.softmax(pair, dim=0)[0].item()
        scores.append(p_good)
    return np.array(scores)


def run_baseline(args) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = BASELINES[args.baseline]
    print(f"Loading {spec['model']}...")
    tok = AutoTokenizer.from_pretrained(spec["model"], trust_remote_code=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = getattr(torch, spec["dtype"])
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        dtype = torch.float16
    else:
        device = torch.device("cpu")
        dtype = torch.float32
    print(f"  device={device}, dtype={dtype}")

    model = AutoModelForCausalLM.from_pretrained(
        spec["model"], dtype=dtype, trust_remote_code=True,
    ).to(device).eval()

    good_id = tok(spec["good_token"], add_special_tokens=False)["input_ids"]
    bad_id = tok(spec["bad_token"], add_special_tokens=False)["input_ids"]
    if len(good_id) != 1 or len(bad_id) != 1:
        print(f"  (warn) good/bad tokens aren't single tokens: "
              f"good={good_id} bad={bad_id}", file=sys.stderr)
        # Use the last sub-token as a pragmatic approximation.
        good_id = good_id[-1]
        bad_id = bad_id[-1]
    else:
        good_id = good_id[0]
        bad_id = bad_id[0]
    print(f"  good_token_id={good_id}, bad_token_id={bad_id}")

    traj_df = pd.read_parquet(args.trajectories)
    traj_df["correct"] = (
        traj_df["final_answer"].astype(str).str.strip()
        == traj_df["gold_answer"].astype(str).str.strip()
    ).astype(int)
    if args.limit_traj:
        # Hold out the last `limit_traj` trajectories — a deterministic val set.
        traj_df = traj_df.sort_values(["problem_id", "trajectory_id"]).tail(args.limit_traj)
    print(f"Evaluating on {len(traj_df)} trajectories")

    rows = []
    prompt_fn = PROMPT_FNS[spec["prompt_style"]]
    t0 = time.time()
    for i, t in enumerate(traj_df.itertuples()):
        steps = list(t.steps)
        if not steps:
            continue
        text = prompt_fn(str(t.problem_text), steps, spec["step_tag"])
        try:
            scores = _prm_score_per_step(
                model, tok, device, text, steps,
                good_id, bad_id, spec["step_tag"], spec["prompt_style"],
            )
        except Exception as e:
            print(f"  (warn) step-score failed for {t.problem_id}/{t.trajectory_id}: {e}")
            continue
        for step_i, p in enumerate(scores):
            rows.append({
                "problem_id": t.problem_id,
                "trajectory_id": int(t.trajectory_id),
                "step_id": step_i,
                "score": float(p),
                "correct": int(t.correct),
                "baseline": args.baseline,
            })
        if (i + 1) % 25 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed * 60
            print(f"  {i+1}/{len(traj_df)} done  rate={rate:.1f} traj/min")

    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)
    print(f"\n✅ {len(df)} step scores → {args.output}")

    # Summary metrics (trajectory-level for head-to-head with our PRM)
    if len(df) > 0:
        traj_agg = (
            df.groupby(["problem_id", "trajectory_id"])
            .agg(mean_score=("score", "mean"),
                 last_score=("score", "last"),
                 correct=("correct", "first"))
            .reset_index()
        )
        if traj_agg["correct"].nunique() >= 2:
            auc_mean = roc_auc_score(traj_agg["correct"], traj_agg["mean_score"])
            auc_last = roc_auc_score(traj_agg["correct"], traj_agg["last_score"])
            brier_mean = brier_score_loss(traj_agg["correct"], traj_agg["mean_score"])
            print(f"\nTrajectory-level ({len(traj_agg)} traj):")
            print(f"  mean_step_score: AUC={auc_mean:.4f}  Brier={brier_mean:.4f}")
            print(f"  last_step_score: AUC={auc_last:.4f}")
        else:
            print("  (only one class in held-out set; cannot compute AUC)")

        # Step-level AUC with step-level label = trajectory correctness
        auc_step = roc_auc_score(df["correct"], df["score"])
        print(f"  step-level AUC (traj-label inherited): {auc_step:.4f}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--trajectories", required=True)
    p.add_argument("--baseline", required=True, choices=list(BASELINES.keys()))
    p.add_argument("--limit-traj", type=int, default=500,
                   help="How many trajectories to evaluate (tail = val set)")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    return run_baseline(args)


if __name__ == "__main__":
    sys.exit(main())
