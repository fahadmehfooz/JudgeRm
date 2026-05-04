"""Train the neural PRM (frozen MiniLM backbone + MLP head) and compare
against the LR calibrator baseline head-to-head.

Usage:

    python scripts/train_neural_prm.py \\
        --trajectories data/raw/gsm8k_r1_scaled.parquet \\
        --judgments data/raw/gsm8k_r1_judgments.parquet \\
        --mc-labels data/raw/step_labels_mc.parquet \\
        --output checkpoints/neural_prm.pt

Omit `--mc-labels` to fall back to trajectory-level labels. (The whole point
of this module is that MC labels win; run once without and once with so we
have that delta for the paper.)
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectories", required=True, type=Path)
    p.add_argument("--judgments", required=True, type=Path)
    p.add_argument("--mc-labels", type=Path, default=None,
                   help="Optional MC-rollout soft labels parquet")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--backbone", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--holdout-frac", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    print(f"Loading trajectories:  {args.trajectories}")
    traj_df = pd.read_parquet(args.trajectories)
    print(f"  {len(traj_df)} trajectories")

    print(f"Loading judgments:     {args.judgments}")
    judge_df = pd.read_parquet(args.judgments)
    print(f"  {len(judge_df)} judgments")

    mc_df = None
    if args.mc_labels:
        print(f"Loading MC labels:     {args.mc_labels}")
        mc_df = pd.read_parquet(args.mc_labels)
        print(f"  {len(mc_df)} MC-labeled steps")

    df = build_training_frame(traj_df, judge_df, mc_df)
    print(f"Built training frame: {len(df)} step rows, "
          f"label mean={float(df['label'].mean()):.3f}")

    # Trajectory-disjoint split.
    rng = np.random.default_rng(args.seed)
    keys = df[["problem_id", "trajectory_id"]].drop_duplicates().reset_index(drop=True)
    perm = rng.permutation(len(keys))
    n_val = max(1, int(len(keys) * args.holdout_frac))
    val_keys = keys.iloc[perm[:n_val]]
    train_keys = keys.iloc[perm[n_val:]]

    def _slice(kf: pd.DataFrame) -> pd.DataFrame:
        return df.merge(kf, on=["problem_id", "trajectory_id"])

    train_df, val_df = _slice(train_keys), _slice(val_keys)
    print(f"Train: {len(train_df)} steps from {len(train_keys)} trajectories")
    print(f"Val:   {len(val_df)} steps from {len(val_keys)} trajectories")

    cfg = NeuralPRMConfig(
        backbone=args.backbone,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    prm = NeuralPRM(config=cfg)
    print(f"\n[neural] fitting with backbone={cfg.backbone}")
    prm.fit(train_df, val_df=val_df, verbose=args.verbose)

    n_metrics = prm.evaluate(val_df)
    print("\n=== Neural PRM (val) ===")
    print(f"  ECE:   {n_metrics.ece:.4f}")
    print(f"  Brier: {n_metrics.brier:.4f}")
    print(f"  AUC:   {n_metrics.auc:.4f}")
    print(f"  N:     {n_metrics.n}")

    # Baseline: LR+isotonic on hand-features only (no text), same val set.
    lr_metrics = calibrator_baseline_metrics(val_df)
    print("\n=== LR calibrator baseline (val, hand-features only) ===")
    print(f"  ECE:   {lr_metrics.ece:.4f}")
    print(f"  Brier: {lr_metrics.brier:.4f}")
    print(f"  AUC:   {lr_metrics.auc:.4f}")
    print(f"  N:     {lr_metrics.n}")

    prm.save(args.output)
    print(f"\n✅ Saved neural PRM → {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
