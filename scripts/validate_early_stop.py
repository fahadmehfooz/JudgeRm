"""Run the early-stop validation: does extracting an answer at the controller's
stop point match the gold? Outputs a per-trajectory CSV + paper-ready summary.

Usage:

    python scripts/validate_early_stop.py \\
        --trajectories data/raw/gsm8k_r1_scaled.parquet \\
        --judgments data/raw/gsm8k_r1_judgments.parquet \\
        --calibrator checkpoints/calibrator.joblib \\
        --threshold 0.8 \\
        --output experiments/early_stop_eval.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from judgerm.calibration import Calibrator
from judgerm.eval_validation import summarize_early_stop, validate_early_stop


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectories", required=True)
    p.add_argument("--judgments", required=True)
    p.add_argument("--calibrator", required=True)
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--stability-window", type=int, default=2)
    p.add_argument("--rating-col", default=None,
                   help="Column in judgments parquet to use (auto-detect if omitted)")
    p.add_argument("--output", default="experiments/early_stop_eval.csv")
    p.add_argument("--summary-json", default=None,
                   help="Optional JSON file to dump headline numbers for paper tables")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    traj = pd.read_parquet(args.trajectories)
    judge = pd.read_parquet(args.judgments)
    cal = Calibrator.load(args.calibrator)

    print(f"Trajectories: {len(traj)}  Judgments: {len(judge)}")
    print(f"Calibrator:   {args.calibrator}")
    print(f"Threshold:    {args.threshold}  stability_window: {args.stability_window}")

    df = validate_early_stop(
        traj, judge, cal,
        threshold=args.threshold,
        stability_window=args.stability_window,
        rating_col=args.rating_col,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\n✅ Per-trajectory results → {out_path}")

    s = summarize_early_stop(df)
    print("\n=== Headline numbers ===")
    for k, v in s.items():
        if isinstance(v, float):
            print(f"  {k:40s} {v:.4f}")
        else:
            print(f"  {k:40s} {v}")

    if args.summary_json:
        Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.summary_json, "w") as f:
            json.dump(s, f, indent=2)
        print(f"\n  Summary JSON → {args.summary_json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
