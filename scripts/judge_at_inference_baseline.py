"""F4: LLM-as-judge-at-inference baseline.

The K9/K17 heads distil the open-judge ensemble into a small MLP. A natural
question: why train the head at all? Could a deployer just call the ensemble
at inference, take the per-step mean, and threshold?

This script computes the step-level AUC of the open ensemble's mean score
on the same 4539-step matched val subset used by Math-Shepherd in R19.
We compare it to:
  - Math-Shepherd-Mistral-7B baseline: step-level AUC 0.7234
  - K9 (MC-supervised head): step-level AUC 0.864
  - LR-on-judge-features baseline: step-level AUC 0.6474

Output: experiments/judge_at_inference_baseline.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MS_CSV = ROOT / "experiments/math_shepherd_baseline.csv"
ENS_PARQUET = ROOT / "data/raw/gsm8k_r1_10k_ensemble.parquet"
OUT_CSV = ROOT / "experiments/judge_at_inference_baseline.csv"
OUT_JSON = ROOT / "experiments/judge_at_inference_baseline.json"

N_BOOT = 500
SEED = 42


def auc(y_true, y_score):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def main() -> int:
    print("Loading math-shepherd val csv (defines the val subset)...", flush=True)
    ms = pd.read_csv(MS_CSV)
    print(f"  shape: {ms.shape}, cols: {ms.columns.tolist()}", flush=True)

    print("\nLoading ensemble.parquet...", flush=True)
    ens = pd.read_parquet(ENS_PARQUET)
    print(f"  shape: {ens.shape}, cols: {ens.columns.tolist()}", flush=True)

    # Inner-join on (problem_id, trajectory_id, step_id) to get only the
    # rows that math-shepherd already evaluated.
    merged = ms.merge(
        ens, on=["problem_id", "trajectory_id", "step_id"],
        how="inner", suffixes=("_ms", "_ens"),
    )
    print(f"\n  merged shape: {merged.shape}", flush=True)
    print(f"  merged cols: {merged.columns.tolist()}", flush=True)

    score_col = None
    for cand in ["mean_score", "ens_mean_score_ens", "mean_rating"]:
        if cand in merged.columns:
            score_col = cand
            break
    if score_col is None:
        print("  ERROR: no ensemble score column found", flush=True)
        return 1
    print(f"  using ensemble score column: {score_col}", flush=True)

    # Drop NaN rows (some steps had no judge ratings)
    sub = merged.dropna(subset=[score_col, "traj_correct"])
    print(f"  after dropna: {sub.shape}", flush=True)

    # Step-level AUC vs trajectory correctness
    y = sub["traj_correct"].values
    scores = {
        "ensemble_mean_at_inference": sub[score_col].values,
        "math_shepherd_baseline": sub["ms_p_plus"].values,
    }
    print(f"\n=== STEP-LEVEL POINT AUC vs traj_correct ===", flush=True)
    point = {}
    for k, p in scores.items():
        a = auc(y, p)
        point[k] = a
        print(f"  {k:>30}: {a:.4f}", flush=True)

    # Bootstrap on step rows
    rng = np.random.default_rng(SEED)
    n = len(sub)
    boot_rows = []
    print(f"\nBootstrapping ({N_BOOT} resamples on n={n} step rows)...", flush=True)
    for b in range(N_BOOT):
        idxs = rng.integers(0, n, size=n)
        yb = y[idxs]
        row = {"boot": b}
        for k, p in scores.items():
            row[f"auc_{k}"] = auc(yb, p[idxs])
        boot_rows.append(row)

    bdf = pd.DataFrame(boot_rows)
    bdf.to_csv(OUT_CSV, index=False)
    print(f"\n✅ wrote {OUT_CSV.name}", flush=True)

    summary = {"n_step_rows": int(n), "n_boot": N_BOOT, "point": point}
    for k in scores:
        col = f"auc_{k}"
        v = bdf[col].dropna()
        summary[col] = {
            "mean": float(v.mean()),
            "ci95_lo": float(np.percentile(v, 2.5)),
            "ci95_hi": float(np.percentile(v, 97.5)),
        }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"✅ wrote {OUT_JSON.name}", flush=True)

    print("\n" + "=" * 80)
    print("BOOTSTRAP STEP-LEVEL AUC SUMMARY")
    print("=" * 80)
    for k, p in scores.items():
        s = summary[f"auc_{k}"]
        print(f"  {k:>30}: {s['mean']:.4f}  [{s['ci95_lo']:.4f}, {s['ci95_hi']:.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
