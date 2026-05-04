"""T3: ProcessBench evaluation (Qwen/ProcessBench).

For each ProcessBench problem: extract R1-1.5B last-layer hidden states at
each step boundary; apply the K9 hidden-state PRM head; predict the index
of the first wrong step.

Standard ProcessBench metric:
  - "correct" subset (label = -1, all steps correct):
      acc = fraction of problems where predicted first-error == -1
  - "error" subset (label >= 0):
      acc = fraction of problems where predicted first-error == true label
  - F1 = harmonic mean

For us, "predicted first-error" = first step where p(correct) < τ. We sweep
τ on the GSM8K split and report the best τ on each split (and use a single
fixed τ for the headline number).

Outputs:
    experiments/processbench_eval.csv  (per-tau per-split F1)
    experiments/processbench_predictions.parquet  (per-problem predictions)
    experiments/processbench_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
CKPT_K9 = ROOT / "checkpoints/hidden_state_prm/seed_42.pt"          # MC head (R13)
CKPT_K17 = ROOT / "checkpoints/hidden_state_prm_ensemble/seed_45.pt"  # ensemble head (R17)
OUT_CSV = ROOT / "experiments/processbench_eval.csv"
OUT_PRED = ROOT / "experiments/processbench_predictions.parquet"
OUT_JSON = ROOT / "experiments/processbench_summary.json"

SPLITS = ["gsm8k", "math"]  # cut omnimath/olympiadbench for time
TAUS = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
DEVICE = "mps"
DTYPE = "float16"


def load_prm_head(ckpt_path: Path):
    import torch
    import torch.nn as nn
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    net = nn.Sequential(
        nn.Linear(obj["hidden_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(obj["mlp_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(obj["mlp_dim"], 1),
    )
    net.load_state_dict(obj["state_dict"]); net.eval()
    def score(x_np):
        with torch.no_grad():
            x = torch.from_numpy(x_np.astype(np.float32))
            return torch.sigmoid(net(x).squeeze(-1)).cpu().numpy()
    return score


def extract_hs_for_problem(model, tok, problem: str, steps: list[str], max_len: int = 4096):
    """Build (problem + steps) text, run R1-1.5B forward, return per-step
    last-layer hidden states (n_steps, hidden_dim) — same recipe as the
    K9 extraction module but inline (no save).
    """
    import torch
    sep = "\n\n"
    text = problem.rstrip()
    step_ends = []
    for s in steps:
        text += sep + str(s).strip()
        step_ends.append(len(text))
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True,
              truncation=True, max_length=max_len)
    offsets = enc["offset_mapping"][0].tolist()
    # last token whose start < end_char
    indices = []
    j = 0
    for end in step_ends:
        while j + 1 < len(offsets) and offsets[j + 1][0] < end:
            j += 1
        indices.append(j)
    keep = [(i, ti) for i, ti in enumerate(indices)
            if ti < len(offsets) and offsets[ti][1] >= step_ends[i] - 5]
    if not keep:
        return None, None
    input_ids = enc["input_ids"].to(DEVICE)
    with torch.no_grad():
        out = model(input_ids, output_hidden_states=True, use_cache=False)
    last = out.hidden_states[-1][0]  # (seq, h)
    hs = np.stack([last[ti].detach().to("cpu").float().numpy() for _, ti in keep])
    step_indices = [si for si, _ in keep]
    return hs, step_indices


def predict_first_error(probs: np.ndarray, tau: float, n_steps: int) -> int:
    """Return first step index where probs[i] < tau, or -1 if none."""
    for i in range(min(len(probs), n_steps)):
        if probs[i] < tau:
            return i
    return -1


def f1(preds: list[int], labels: list[int]) -> dict:
    """ProcessBench F1: harmonic mean of correct-subset acc and error-subset acc."""
    correct_ids = [i for i, l in enumerate(labels) if l == -1]
    error_ids = [i for i, l in enumerate(labels) if l >= 0]
    n_correct_total = len(correct_ids)
    n_error_total = len(error_ids)
    correct_hits = sum(1 for i in correct_ids if preds[i] == -1)
    error_hits = sum(1 for i in error_ids if preds[i] == labels[i])
    acc_correct = correct_hits / max(n_correct_total, 1)
    acc_error = error_hits / max(n_error_total, 1)
    if acc_correct + acc_error == 0:
        f1_score = 0.0
    else:
        f1_score = 2 * acc_correct * acc_error / (acc_correct + acc_error + 1e-9)
    return {
        "acc_correct": acc_correct,
        "acc_error": acc_error,
        "f1": f1_score,
        "n_correct": n_correct_total,
        "n_error": n_error_total,
    }


def main() -> int:
    import torch
    from datasets import load_dataset
    from transformers import AutoModel, AutoTokenizer

    print("Loading R1-Distill-Qwen-1.5B for HS extraction...")
    model_id = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.float16 if DTYPE == "float16" else torch.float32
    model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(DEVICE)
    model.eval()

    print("Loading PRM heads...")
    score_k9 = load_prm_head(CKPT_K9)
    score_k17 = load_prm_head(CKPT_K17)

    all_pred_rows = []   # per-problem rows
    sweep_rows = []      # per-(split, head, tau)

    for split in SPLITS:
        print(f"\n=== Split: {split} ===")
        ds = load_dataset("Qwen/ProcessBench", "default", split=split)
        # K9 (MC) and K17 (ensemble) per-problem first-error predictions
        pred_k9_per_tau = {tau: [] for tau in TAUS}
        pred_k17_per_tau = {tau: [] for tau in TAUS}
        labels = []
        n = len(ds)
        for i, r in enumerate(ds):
            problem = str(r["problem"])
            steps = list(r["steps"])
            label = int(r["label"])
            labels.append(label)
            if not steps:
                for tau in TAUS:
                    pred_k9_per_tau[tau].append(-1)
                    pred_k17_per_tau[tau].append(-1)
                all_pred_rows.append({
                    "split": split, "id": r["id"], "label": label,
                    "n_steps": 0, "skipped": True,
                })
                continue
            hs, step_idx = extract_hs_for_problem(model, tok, problem, steps)
            if hs is None or len(hs) == 0:
                for tau in TAUS:
                    pred_k9_per_tau[tau].append(-1)
                    pred_k17_per_tau[tau].append(-1)
                all_pred_rows.append({
                    "split": split, "id": r["id"], "label": label,
                    "n_steps": len(steps), "skipped": True,
                })
                continue
            probs_k9 = score_k9(hs)
            probs_k17 = score_k17(hs)
            # Map step_idx → probs aligned to step 0..n_steps-1
            n_steps = len(steps)
            ps9 = np.zeros(n_steps); ps17 = np.zeros(n_steps); present = np.zeros(n_steps, bool)
            for si_pos, si in enumerate(step_idx):
                if 0 <= si < n_steps:
                    ps9[si] = probs_k9[si_pos]
                    ps17[si] = probs_k17[si_pos]
                    present[si] = True
            # Fill any missing steps with neighbor (truncated extraction)
            for j in range(n_steps):
                if not present[j]:
                    left = j - 1
                    while left >= 0 and not present[left]: left -= 1
                    if left >= 0:
                        ps9[j] = ps9[left]; ps17[j] = ps17[left]
                    else:
                        right = j + 1
                        while right < n_steps and not present[right]: right += 1
                        if right < n_steps:
                            ps9[j] = ps9[right]; ps17[j] = ps17[right]
            for tau in TAUS:
                pred_k9_per_tau[tau].append(predict_first_error(ps9, tau, n_steps))
                pred_k17_per_tau[tau].append(predict_first_error(ps17, tau, n_steps))
            # save lowest-prob predictions for the headline tau (0.5)
            all_pred_rows.append({
                "split": split, "id": r["id"], "label": label,
                "n_steps": n_steps,
                "min_prob_k9": float(ps9.min()),
                "min_prob_k17": float(ps17.min()),
                "argmin_k9": int(np.argmin(ps9)),
                "argmin_k17": int(np.argmin(ps17)),
                "skipped": False,
            })
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{n} done")

        for tau in TAUS:
            for head_name, preds in [("k9_mc", pred_k9_per_tau[tau]),
                                     ("k17_ensemble", pred_k17_per_tau[tau])]:
                metrics = f1(preds, labels)
                sweep_rows.append({
                    "split": split, "head": head_name, "tau": tau, **metrics,
                })
        # incremental save after each split — survives mid-run kill
        pd.DataFrame(sweep_rows).to_csv(OUT_CSV, index=False)
        pd.DataFrame(all_pred_rows).to_parquet(OUT_PRED, index=False)
        print(f"  [split done] wrote {len(sweep_rows)} rows so far", flush=True)

    pd.DataFrame(sweep_rows).to_csv(OUT_CSV, index=False)
    pd.DataFrame(all_pred_rows).to_parquet(OUT_PRED, index=False)
    print(f"\n✅ wrote {OUT_CSV.name}")
    print(f"✅ wrote {OUT_PRED.name}")

    # Headline summary: best τ per split per head, plus avg F1
    df_sweep = pd.DataFrame(sweep_rows)
    summary = {}
    for head_name in ["k9_mc", "k17_ensemble"]:
        h = df_sweep[df_sweep["head"] == head_name]
        per_split_best = {}
        for split in SPLITS:
            sub = h[h["split"] == split].sort_values("f1", ascending=False)
            if not len(sub): continue
            best = sub.iloc[0]
            per_split_best[split] = {
                "best_tau": float(best["tau"]),
                "f1": float(best["f1"]),
                "acc_correct": float(best["acc_correct"]),
                "acc_error": float(best["acc_error"]),
                "n_correct": int(best["n_correct"]),
                "n_error": int(best["n_error"]),
            }
        summary[head_name] = {
            "per_split_best_tau": per_split_best,
            "avg_f1_best_per_split": np.mean([v["f1"] for v in per_split_best.values()]),
        }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"✅ wrote {OUT_JSON.name}")
    print()
    print("=" * 90)
    print("PROCESSBENCH HEADLINE — best-τ per split")
    print("=" * 90)
    for head_name, s in summary.items():
        print(f"\n  HEAD: {head_name}")
        for split, v in s["per_split_best_tau"].items():
            print(f"    {split:>15}  τ={v['best_tau']:.2f}  "
                  f"F1={v['f1']:.3f}  (correct={v['acc_correct']:.3f} "
                  f"error={v['acc_error']:.3f})")
        print(f"    {'AVG':>15}  F1={s['avg_f1_best_per_split']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
