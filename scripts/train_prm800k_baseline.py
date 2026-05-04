"""Train PRM800K "frontier supervision ceiling" baselines and evaluate
against our JudgeRM-trained PRMs on held-out MATH trajectories.

This is the Day-3 Agent-J baseline from PAPER_PLAN.md. It answers:

    "What if we'd trained on PRM800K's human step labels instead of our
     MC-rollout labels? How much accuracy do we lose?"

Usage:

    python scripts/train_prm800k_baseline.py \\
        --prm800k-cache data/raw/prm800k \\
        --eval-trajectories data/raw/math_r1.parquet \\
        --eval-judgments  data/raw/math_r1_judgments.parquet \\
        --output checkpoints/prm800k_baseline \\
        --max-rows 50000

Outputs:
  * `checkpoints/prm800k_baseline/calibrator.joblib` — LR+isotonic on PRM800K
  * `checkpoints/prm800k_baseline/neural.pt`        — MiniLM+MLP on PRM800K
  * `checkpoints/prm800k_baseline/comparison.csv`   — head-to-head metrics

If the dataset download fails (URL gone, offline, etc.), the script logs a
clear "stub" message and exits 0 — a human can drop the parquet at
`prm800k-cache/prm800k.parquet` and re-run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from judgerm.neural_prm import (
    NeuralPRM,
    NeuralPRMConfig,
    build_training_frame,
    calibrator_baseline_metrics,
)
from judgerm.prm800k_baseline import (
    PRM800K_BASELINE_VERSION,
    build_prm800k_training_frame,
    download_prm800k,
    evaluate_on_judgerm,
    load_prm800k_labels,
    train_prm800k_calibrator,
    train_prm800k_neural,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--prm800k-cache", type=Path,
                   default=Path("data/raw/prm800k"),
                   help="Directory holding prm800k.parquet (will download if missing)")
    p.add_argument("--eval-trajectories", type=Path,
                   default=Path("data/raw/math_r1.parquet"),
                   help="JudgeRM held-out trajectories (eval target)")
    p.add_argument("--eval-judgments", type=Path,
                   default=Path("data/raw/math_r1_judgments.parquet"),
                   help="Judgments parquet for the eval trajectories")
    p.add_argument("--output", type=Path,
                   default=Path("checkpoints/prm800k_baseline"),
                   help="Where to write trained artifacts + comparison.csv")
    p.add_argument("--max-rows", type=int, default=50000,
                   help="Cap PRM800K rows used for training (laptop-friendly)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force-download", action="store_true")
    p.add_argument("--skip-neural", action="store_true",
                   help="Skip NeuralPRM training (calibrator-only smoke run)")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"[prm800k-baseline v{PRM800K_BASELINE_VERSION}]")
    print(f"  Cache dir:           {args.prm800k_cache}")
    print(f"  Eval trajectories:   {args.eval_trajectories}")
    print(f"  Eval judgments:      {args.eval_judgments}")
    print(f"  Output dir:          {args.output}")

    # 1. Download (idempotent).
    print("\n[1/5] Downloading PRM800K (or using cache)…")
    status = download_prm800k(args.prm800k_cache, force=args.force_download)
    print(f"  source: {status.source}  rows: {status.n_rows}")
    if status.source == "stub":
        print(f"  ❌ Download failed: {status.error}")
        print(f"  Drop a parquet at {status.path} and re-run.")
        return 0

    # 2. Load + tidy.
    print("\n[2/5] Loading + tidying PRM800K labels…")
    tidy = load_prm800k_labels(status.path, max_rows=args.max_rows)
    print(f"  {len(tidy)} step rows after rating filter + cap")
    label_dist = tidy["step_label"].value_counts().sort_index().to_dict()
    print(f"  label distribution: {label_dist}")

    # Trajectory-disjoint split on the synthetic problem_id so the calibrator's
    # internal val signals aren't completely redundant with the eval frame.
    rng = np.random.default_rng(args.seed)
    pids = tidy["problem_id"].drop_duplicates().reset_index(drop=True)
    perm = rng.permutation(len(pids))
    n_val = max(1, int(len(pids) * 0.2))
    val_pids = set(pids.iloc[perm[:n_val]])
    train_df = tidy[~tidy["problem_id"].isin(val_pids)].reset_index(drop=True)
    val_df = tidy[tidy["problem_id"].isin(val_pids)].reset_index(drop=True)
    print(f"  train: {len(train_df)} rows from {len(pids) - n_val} problems")
    print(f"  val:   {len(val_df)} rows from {n_val} problems")

    # 3. LR calibrator.
    print("\n[3/5] Training PRM800K LR+isotonic calibrator…")
    cal = train_prm800k_calibrator(train_df)
    cal_path = args.output / "calibrator.joblib"
    cal.save(cal_path)
    print(f"  saved → {cal_path}")

    # 4. Neural PRM (optional; on real MiniLM, ~minutes on CPU).
    neural = None
    if not args.skip_neural:
        print("\n[4/5] Training PRM800K NeuralPRM (MiniLM + MLP)…")
        cfg = NeuralPRMConfig(
            max_epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            patience=3,
        )
        neural = train_prm800k_neural(
            train_df, config=cfg, val_df=val_df, verbose=args.verbose,
        )
        n_path = args.output / "neural.pt"
        neural.save(n_path)
        print(f"  saved → {n_path}")
    else:
        print("\n[4/5] Skipping NeuralPRM training (--skip-neural).")

    # 5. Evaluate on JudgeRM held-out MATH trajectories + train a JudgeRM-MC
    # comparator on the same eval frame for the "delta" we want.
    print("\n[5/5] Evaluating on JudgeRM held-out MATH trajectories…")
    if not args.eval_trajectories.exists() or not args.eval_judgments.exists():
        print(f"  ⚠️  eval parquets not found; skipping eval.")
        print(f"     trajectories: {args.eval_trajectories} exists={args.eval_trajectories.exists()}")
        print(f"     judgments:    {args.eval_judgments} exists={args.eval_judgments.exists()}")
        return 0

    traj_df = pd.read_parquet(args.eval_trajectories)
    judge_df = pd.read_parquet(args.eval_judgments)
    eval_frame = build_training_frame(traj_df, judge_df, mc_df=None)
    print(f"  eval frame: {len(eval_frame)} step rows")

    rows: list[dict] = []

    # PRM800K-trained calibrator on JudgeRM eval.
    cal_eval = evaluate_on_judgerm(cal, eval_frame)
    rows.append({
        "method": "prm800k_calibrator", **_metrics_dict(cal_eval),
    })
    print(f"  PRM800K calibrator   → ECE={cal_eval.ece:.4f} "
          f"Brier={cal_eval.brier:.4f} AUC={cal_eval.auc:.4f}")

    if neural is not None:
        n_eval = evaluate_on_judgerm(neural, eval_frame)
        rows.append({
            "method": "prm800k_neural", **_metrics_dict(n_eval),
        })
        print(f"  PRM800K neural       → ECE={n_eval.ece:.4f} "
              f"Brier={n_eval.brier:.4f} AUC={n_eval.auc:.4f}")

    # JudgeRM-MC LR baseline (same eval frame, fit-on-eval; this is the
    # closest in-domain comparator we have without a separate JudgeRM holdout).
    judgerm_lr = calibrator_baseline_metrics(eval_frame)
    rows.append({
        "method": "judgerm_lr_baseline_on_eval", **_metrics_dict(judgerm_lr),
    })
    print(f"  JudgeRM LR (in-eval) → ECE={judgerm_lr.ece:.4f} "
          f"Brier={judgerm_lr.brier:.4f} AUC={judgerm_lr.auc:.4f}")

    table = pd.DataFrame(rows)
    csv_path = args.output / "comparison.csv"
    table.to_csv(csv_path, index=False)
    print(f"\n✅ Comparison written → {csv_path}")
    print(table.to_string(index=False))
    return 0


def _metrics_dict(m) -> dict:
    return {"ece": m.ece, "brier": m.brier, "auc": m.auc, "n": m.n}


if __name__ == "__main__":
    sys.exit(main())
