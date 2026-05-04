"""Hard-negative-mined calibrator runner (Day-4 ablation).

Reads a trajectories parquet + an ENSEMBLE judgments parquet (one row per
(problem, trajectory, step) with `mean_score`/`std_score` and per-judge score
columns), runs an alpha sweep over the disagreement weighting scheme, and
prints a table comparing AUC / ECE / Brier across alphas.

The ensemble judgments parquet must already be in wide form. Convert from
long form (one row per judge) like:

    long = pd.read_parquet("data/raw/gsm8k_r1_judgments.parquet")
    wide = (
        long.pivot_table(
            index=["problem_id", "trajectory_id", "step_id"],
            columns="judge_name", values="score",
        )
        .add_suffix("_score").reset_index()
    )
    wide["mean_score"] = wide.filter(like="_score").mean(axis=1)
    wide["std_score"]  = wide.filter(like="_score").std(axis=1, ddof=0)
    wide.to_parquet("data/raw/ensemble_wide.parquet")

Usage:
    python scripts/train_hard_neg_calibrator.py \\
        --trajectories data/raw/gsm8k_r1_scaled.parquet \\
        --judgments    data/raw/ensemble_wide.parquet \\
        --eval-trajectories data/raw/math_r1.parquet \\
        --eval-judgments    data/raw/math_ensemble_wide.parquet \\
        --alphas 0 1 2 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from judgerm.hard_neg_mining import evaluate_hard_negative_lift


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectories", required=True, type=Path)
    p.add_argument("--judgments", required=True, type=Path)
    p.add_argument("--eval-trajectories", type=Path, default=None,
                   help="Eval trajectories parquet; defaults to --trajectories")
    p.add_argument("--eval-judgments", type=Path, default=None,
                   help="Eval ensemble judgments parquet; defaults to --judgments")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 1.0, 2.0, 5.0])
    p.add_argument("--score-col", default="mean_score")
    p.add_argument("--output", type=Path, default=Path("experiments/ablations/hard_neg_sweep.csv"))
    return p.parse_args()


def main() -> int:
    args = parse_args()

    traj_df = pd.read_parquet(args.trajectories)
    judge_df = pd.read_parquet(args.judgments)
    eval_traj_df = pd.read_parquet(args.eval_trajectories) if args.eval_trajectories else traj_df
    eval_judge_df = pd.read_parquet(args.eval_judgments) if args.eval_judgments else judge_df

    print(f"Train: {len(traj_df)} traj, {len(judge_df)} judge rows")
    print(f"Eval:  {len(eval_traj_df)} traj, {len(eval_judge_df)} judge rows")
    print(f"Alpha sweep: {args.alphas}")

    table = evaluate_hard_negative_lift(
        traj_df, judge_df, eval_traj_df, eval_judge_df,
        alpha_sweep=args.alphas, score_col=args.score_col,
    )
    print("\n=== Hard-negative mining alpha sweep ===")
    print(table.to_string(index=False))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"\nSaved sweep table -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
