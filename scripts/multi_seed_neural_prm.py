"""Multi-seed neural PRM training to produce confidence intervals on AUC.

Reviewer-credible: report mean ± std across 5 seeds.

Usage:
    python scripts/multi_seed_neural_prm.py \\
        --trajectories data/raw/gsm8k_r1_10k.parquet \\
        --judgments data/raw/gsm8k_r1_10k_qwen_judgments.parquet \\
        --mc-labels data/raw/step_labels_mc.parquet \\
        --seeds 42 0 1 2 3 \\
        --out experiments/multi_seed_neural_prm.csv
"""

from __future__ import annotations

import argparse
import json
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectories", required=True, type=Path)
    p.add_argument("--judgments", required=True, type=Path)
    p.add_argument("--mc-labels", default=None, type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--holdout-frac", type=float, default=0.2)
    p.add_argument("--out", default="experiments/multi_seed_neural_prm.csv", type=Path)
    p.add_argument("--summary-json", default="experiments/multi_seed_neural_prm_summary.json", type=Path)
    return p.parse_args()


def main() -> int:
    args = parse_args()

    print(f"Loading trajectories:  {args.trajectories}")
    traj = pd.read_parquet(args.trajectories)
    print(f"Loading judgments:     {args.judgments}")
    judge = pd.read_parquet(args.judgments)
    mc = pd.read_parquet(args.mc_labels) if args.mc_labels and args.mc_labels.exists() else None
    if mc is not None:
        print(f"Loading MC labels:     {args.mc_labels} ({len(mc)} rows)")

    df = build_training_frame(traj, judge, mc)
    print(f"Built frame: {len(df)} step rows; label mean {df['label'].mean():.3f}")

    rows: list[dict] = []
    for seed in args.seeds:
        print(f"\n=== seed={seed} ===")
        rng = np.random.default_rng(seed)
        keys = df[["problem_id", "trajectory_id"]].drop_duplicates().reset_index(drop=True)
        perm = rng.permutation(len(keys))
        n_val = max(1, int(len(keys) * args.holdout_frac))
        val_keys = keys.iloc[perm[:n_val]]
        train_keys = keys.iloc[perm[n_val:]]
        train_df = df.merge(train_keys, on=["problem_id", "trajectory_id"])
        val_df = df.merge(val_keys, on=["problem_id", "trajectory_id"])

        cfg = NeuralPRMConfig(
            max_epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=seed,
        )
        prm = NeuralPRM(config=cfg)
        prm.fit(train_df, val_df=val_df, verbose=False)
        n_metrics = prm.evaluate(val_df)
        lr_metrics = calibrator_baseline_metrics(val_df)

        rows.append({
            "seed": seed,
            "n_train": len(train_df),
            "n_val": len(val_df),
            "neural_auc": n_metrics.auc,
            "neural_brier": n_metrics.brier,
            "neural_ece": n_metrics.ece,
            "lr_auc": lr_metrics.auc,
            "lr_brier": lr_metrics.brier,
            "lr_ece": lr_metrics.ece,
        })
        print(f"  Neural AUC={n_metrics.auc:.4f}  Brier={n_metrics.brier:.4f}  ECE={n_metrics.ece:.4f}")
        print(f"  LR     AUC={lr_metrics.auc:.4f}  Brier={lr_metrics.brier:.4f}  ECE={lr_metrics.ece:.4f}")

    out_df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)

    summary = {
        "n_seeds": len(args.seeds),
        "seeds": args.seeds,
        "neural_auc_mean": float(out_df["neural_auc"].mean()),
        "neural_auc_std": float(out_df["neural_auc"].std(ddof=1)),
        "neural_brier_mean": float(out_df["neural_brier"].mean()),
        "neural_brier_std": float(out_df["neural_brier"].std(ddof=1)),
        "lr_auc_mean": float(out_df["lr_auc"].mean()),
        "lr_auc_std": float(out_df["lr_auc"].std(ddof=1)),
        "lr_brier_mean": float(out_df["lr_brier"].mean()),
        "lr_brier_std": float(out_df["lr_brier"].std(ddof=1)),
        "auc_lift_mean": float((out_df["neural_auc"] - out_df["lr_auc"]).mean()),
        "auc_lift_std": float((out_df["neural_auc"] - out_df["lr_auc"]).std(ddof=1)),
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2))

    print()
    print("=== Multi-seed summary ===")
    print(f"Neural AUC: {summary['neural_auc_mean']:.4f} ± {summary['neural_auc_std']:.4f}")
    print(f"LR     AUC: {summary['lr_auc_mean']:.4f} ± {summary['lr_auc_std']:.4f}")
    print(f"Neural-LR lift: {summary['auc_lift_mean']:.4f} ± {summary['auc_lift_std']:.4f}")
    print(f"\n✅ Per-seed → {args.out}")
    print(f"   Summary → {args.summary_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
