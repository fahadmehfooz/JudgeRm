"""Train the MVP PRM calibrator from judged trajectories.

Input: two parquet files produced by earlier steps:
  * trajectories (from generate_trajectories.py): has `problem_id`, `trajectory_id`,
    `steps`, `final_answer`, `gold_answer`
  * judgments (from judge_smoke.py): has `problem_id`, `trajectory_id`, `step_id`, `rating`

Output: checkpoints/calibrator.joblib

Labeling scheme:
  * y = 1 if trajectory.final_answer == trajectory.gold_answer else 0
  * Each step in the trajectory inherits the trajectory-level label.
  * This is a weak label — not every step is the "cause" of success — but at
    MVP scale it's enough signal for the calibrator to learn basic patterns.
  * Paper version would use step-level correctness via MCTS-rollouts or similar.

Usage:
    python scripts/train_prm.py \\
        --trajectories data/raw/gsm8k_r1_scaled.parquet \\
        --judgments data/raw/gsm8k_r1_judgments.parquet \\
        --output checkpoints/calibrator.joblib
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from judgerm.calibration import Calibrator
from judgerm.features import FEATURE_NAMES, trajectory_to_features


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectories", required=True)
    p.add_argument("--judgments", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--holdout-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _build_dataset(
    traj_df: pd.DataFrame,
    judge_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Join judgments onto trajectories and produce (X, y, audit_df).

    Every row in the returned X is one step. y is the trajectory-level correctness.
    audit_df keeps the metadata for analysis.
    """
    # Trajectory-level correctness
    traj_df = traj_df.copy()
    traj_df["correct"] = (
        traj_df["final_answer"].astype(str).str.strip()
        == traj_df["gold_answer"].astype(str).str.strip()
    )

    # Index judgments by (problem_id, trajectory_id, step_id)
    judge_df = judge_df.copy()

    rows_X: list[np.ndarray] = []
    rows_y: list[int] = []
    audit_rows: list[dict] = []

    for _, t in traj_df.iterrows():
        steps = list(t["steps"])
        pid, tid = t["problem_id"], int(t["trajectory_id"])

        # Per-step ratings from judge_df
        ratings: list[float] = []
        for step_id in range(len(steps)):
            match = judge_df[
                (judge_df["problem_id"] == pid)
                & (judge_df["trajectory_id"] == tid)
                & (judge_df["step_id"] == step_id)
            ]
            if len(match) > 0 and not pd.isna(match.iloc[0]["rating"]):
                ratings.append(float(match.iloc[0]["rating"]))
            else:
                ratings.append(3.0)  # neutral default if missing

        feats = trajectory_to_features(steps, ratings)
        label = int(t["correct"])

        for step_id, row_feat in enumerate(feats):
            rows_X.append(row_feat)
            rows_y.append(label)
            audit_rows.append({
                "problem_id": pid,
                "trajectory_id": tid,
                "step_id": step_id,
                "correct": label,
                "rating": ratings[step_id],
            })

    X = np.stack(rows_X)
    y = np.array(rows_y, dtype=np.int32)
    return X, y, pd.DataFrame(audit_rows)


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    print(f"Loading trajectories: {args.trajectories}")
    traj_df = pd.read_parquet(args.trajectories)
    print(f"  {len(traj_df)} trajectories")

    print(f"Loading judgments:    {args.judgments}")
    judge_df = pd.read_parquet(args.judgments)
    print(f"  {len(judge_df)} judgments")

    X, y, audit = _build_dataset(traj_df, judge_df)
    print(f"Built dataset: X shape {X.shape}, y shape {y.shape}")
    print(f"  Class balance: {y.mean():.2%} correct, {1 - y.mean():.2%} incorrect")

    # Split by trajectory to avoid leakage (steps from the same trajectory
    # can't be split across train/val)
    unique_traj = audit[["problem_id", "trajectory_id"]].drop_duplicates().reset_index(drop=True)
    idx = np.arange(len(unique_traj))
    rng.shuffle(idx)
    split = int(len(idx) * (1 - args.holdout_frac))
    train_keys = unique_traj.iloc[idx[:split]]
    val_keys = unique_traj.iloc[idx[split:]]

    train_mask = audit.merge(train_keys, on=["problem_id", "trajectory_id"], how="inner").index
    val_mask = audit.merge(val_keys, on=["problem_id", "trajectory_id"], how="inner").index

    X_train = X[train_mask]
    y_train = y[train_mask]
    X_val = X[val_mask]
    y_val = y[val_mask]

    print(f"Train: {len(X_train)} steps from {len(train_keys)} trajectories")
    print(f"Val:   {len(X_val)} steps from {len(val_keys)} trajectories")

    cal = Calibrator().fit(X_train, y_train, feature_names=FEATURE_NAMES)

    train_metrics = cal.evaluate(X_train, y_train)
    val_metrics = cal.evaluate(X_val, y_val)

    print("\n=== Train ===")
    print(f"  ECE:   {train_metrics.ece:.4f}")
    print(f"  Brier: {train_metrics.brier:.4f}")
    print(f"  AUC:   {train_metrics.auc:.4f}")
    print(f"  N:     {train_metrics.n}")

    print("\n=== Val ===")
    print(f"  ECE:   {val_metrics.ece:.4f}")
    print(f"  Brier: {val_metrics.brier:.4f}")
    print(f"  AUC:   {val_metrics.auc:.4f}")
    print(f"  N:     {val_metrics.n}")

    out_path = Path(args.output)
    cal.save(out_path)
    print(f"\n✅ Saved calibrator → {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
