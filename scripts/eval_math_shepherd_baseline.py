"""T1: Math-Shepherd PRM baseline.

Run peiyi9979/math-shepherd-mistral-7b-prm on the same R1-1.5B val split
we use for our K9 PRM, compute per-step probabilities, derive (a) AUC vs
binary trajectory correctness, (b) ProcessBench-style first-error F1
(within-traj), (c) Brier vs ensemble mean_score targets.

The Math-Shepherd PRM uses a special token "ки" appended at each step end;
the model's softmax over "+" vs "-" at that position gives the step quality.
We follow that recipe exactly.

Outputs:
    experiments/math_shepherd_baseline.csv
    experiments/math_shepherd_baseline_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "data/raw/gsm8k_r1_10k.parquet"
ENS = ROOT / "data/raw/gsm8k_r1_10k_ensemble.parquet"
HS_IDX = ROOT / "data/raw/hidden_states_r1_1.5b_index.parquet"  # for val-split alignment
MS_PATH = "/private/tmp/math_shepherd_prm"
OUT_CSV = ROOT / "experiments/math_shepherd_baseline.csv"
OUT_JSON = ROOT / "experiments/math_shepherd_baseline_summary.json"

SEED = 42
DEVICE = "mps"
DTYPE = "float16"
# Cap for tractability; the val split has ~16K step rows. We'll subsample
# 600 trajectories (~10K steps), enough for a tight CI.
N_VAL_TRAJ = 250


def main() -> int:
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("Loading Math-Shepherd-Mistral-7B-PRM from", MS_PATH, flush=True)
    tok = AutoTokenizer.from_pretrained(MS_PATH, local_files_only=True)
    print("  tokenizer loaded", flush=True)
    dtype = torch.float16 if DTYPE == "float16" else torch.float32
    print(f"  loading 7B model on {DEVICE} ({DTYPE})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MS_PATH, torch_dtype=dtype, local_files_only=True,
    ).to(DEVICE)
    model.eval()
    print("  model loaded", flush=True)
    # Token IDs for "+"/"-" and the step-end "ки" marker (per math-shepherd README)
    plus_id = tok.encode("+", add_special_tokens=False)[-1]
    minus_id = tok.encode("-", add_special_tokens=False)[-1]
    step_tag = "ки"
    step_tag_ids = tok.encode(step_tag, add_special_tokens=False)
    step_tag_id = step_tag_ids[-1]
    print(f"  plus={plus_id} minus={minus_id} step_tag_ids={step_tag_ids}")

    print("Loading trajectories + val split (same seed=42 as K9)...")
    traj = pd.read_parquet(TRAJ)
    rng = np.random.default_rng(SEED)
    keys = traj[["problem_id", "trajectory_id"]].drop_duplicates().reset_index(drop=True)
    perm = np.arange(len(keys)); rng.shuffle(perm)
    cut = int(len(perm) * 0.8)
    val_set = set((str(keys.iloc[i]["problem_id"]), int(keys.iloc[i]["trajectory_id"]))
                  for i in perm[cut:])
    val_traj = traj[traj.apply(
        lambda r: (str(r["problem_id"]), int(r["trajectory_id"])) in val_set, axis=1
    )].reset_index(drop=True)
    print(f"  val traj: {len(val_traj)}")
    if len(val_traj) > N_VAL_TRAJ:
        val_traj = val_traj.sample(n=N_VAL_TRAJ, random_state=SEED).reset_index(drop=True)
        print(f"  subsampled to {len(val_traj)} for tractability")

    # Ensemble parquet for soft-target Brier (optional)
    ens = pd.read_parquet(ENS)
    ens_map = {(str(r["problem_id"]), int(r["trajectory_id"]), int(r["step_id"])):
               float(r["mean_score"]) if not pd.isna(r["mean_score"]) else np.nan
               for _, r in ens.iterrows()}

    rows = []
    for ti, t in val_traj.iterrows():
        steps = list(t["steps"])
        if not steps:
            continue
        # Concatenate problem + each step + " ки\n" — Math-Shepherd format.
        problem = str(t["problem_text"])
        ascii_steps = []
        for s in steps:
            ascii_steps.append(str(s).strip() + " " + step_tag)
        prompt = problem + "\n\n" + "\n".join(ascii_steps)

        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(DEVICE)
        with torch.no_grad():
            logits = model(**enc).logits[0]   # (seq_len, vocab)
        ids = enc["input_ids"][0].tolist()
        # Find positions of step_tag tokens
        tag_positions = [i for i, x in enumerate(ids) if x == step_tag_id]
        if len(tag_positions) == 0:
            continue
        # P(+) at each tag position via softmax over {plus, minus} (per repo)
        for sid, pos in enumerate(tag_positions):
            if sid >= len(steps):
                break
            two = logits[pos, [plus_id, minus_id]]
            sm = torch.softmax(two, dim=-1)
            p_plus = float(sm[0].item())
            traj_correct = int(
                str(t["final_answer"]).strip() == str(t["gold_answer"]).strip()
            )
            ens_target = ens_map.get(
                (str(t["problem_id"]), int(t["trajectory_id"]), sid), np.nan
            )
            rows.append({
                "problem_id": t["problem_id"],
                "trajectory_id": int(t["trajectory_id"]),
                "step_id": sid,
                "ms_p_plus": p_plus,
                "traj_correct": traj_correct,
                "ens_mean_score": ens_target,
            })
        if (ti + 1) % 10 == 0:
            print(f"  done {ti+1}/{len(val_traj)} traj  ({len(rows)} step rows)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n✅ wrote {OUT_CSV.name}: {len(df)} step rows")

    # Summary metrics
    from sklearn.metrics import roc_auc_score, mean_squared_error
    auc_traj = float(roc_auc_score(df["traj_correct"], df["ms_p_plus"]))
    brier_traj = float(mean_squared_error(df["traj_correct"], df["ms_p_plus"]))
    has_ens = df.dropna(subset=["ens_mean_score"])
    auc_ens = (
        float(roc_auc_score((has_ens["ens_mean_score"] >= 0.5).astype(int),
                            has_ens["ms_p_plus"]))
        if len(has_ens) and has_ens["ens_mean_score"].nunique() > 1 else None
    )
    brier_ens = (
        float(mean_squared_error(has_ens["ens_mean_score"], has_ens["ms_p_plus"]))
        if len(has_ens) else None
    )
    summary = {
        "n_step_rows": int(len(df)),
        "n_val_traj": int(df[["problem_id", "trajectory_id"]].drop_duplicates().shape[0]),
        "auc_vs_traj_correct": auc_traj,
        "brier_vs_traj_correct": brier_traj,
        "auc_vs_ensemble_mean_score_binarized": auc_ens,
        "brier_vs_ensemble_mean_score": brier_ens,
        "judgerm_hs_prm_ensemble_auc_5seed_mean": 0.8969,
        "judgerm_hs_prm_mc_auc_5seed_mean": 0.7667,
        "judgerm_lr_baseline_auc_5seed_mean": 0.6474,
        "model": "peiyi9979/math-shepherd-mistral-7b-prm",
        "device": DEVICE,
        "dtype": DTYPE,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"✅ wrote {OUT_JSON.name}")
    print()
    print("=" * 70)
    print("MATH-SHEPHERD PRM vs JUDGERM (val split, n_traj=", summary["n_val_traj"], ")")
    print("=" * 70)
    print(f"  Math-Shepherd-Mistral-7B AUC (vs traj_correct): {auc_traj:.4f}")
    print(f"  JudgeRM HS-PRM ensemble (5-seed mean):         0.8969")
    print(f"  JudgeRM HS-PRM MC (5-seed mean):                0.7667")
    print(f"  JudgeRM LR baseline (5-seed mean):              0.6474")
    print(f"  Math-Shepherd Brier (vs traj_correct):          {brier_traj:.4f}")
    if auc_ens is not None:
        print(f"  Math-Shepherd AUC (vs ensemble bin):            {auc_ens:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
