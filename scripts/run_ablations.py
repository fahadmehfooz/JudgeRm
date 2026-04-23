"""Ablations for the paper:
  1. Threshold sweep — savings/accuracy Pareto curve
  2. Calibration on/off — ECE and downstream controller behavior
  3. Per-feature ablation (which features matter)

All of these reuse existing trajectories + judgments — no GPU spend.

Usage:
    python scripts/run_ablations.py \\
        --trajectories data/raw/gsm8k_r1_scaled.parquet \\
        --judgments data/raw/gsm8k_r1_judgments.parquet \\
        --output-dir experiments/ablations/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from judgerm.calibration import Calibrator, _brier, _expected_calibration_error
from judgerm.controller import retrospective_stop
from judgerm.features import FEATURE_NAMES, trajectory_to_features


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectories", required=True)
    p.add_argument("--judgments", required=True)
    p.add_argument("--output-dir", default="experiments/ablations")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--holdout-frac", type=float, default=0.2)
    return p.parse_args()


def _build_dataset(traj_df, judge_df):
    traj_df = traj_df.copy()
    traj_df["correct"] = (
        traj_df["final_answer"].astype(str).str.strip()
        == traj_df["gold_answer"].astype(str).str.strip()
    )
    traj_steps = {}
    traj_ratings = {}
    traj_labels = {}
    rows_X, rows_y, audit = [], [], []
    for _, t in traj_df.iterrows():
        steps = list(t["steps"])
        pid, tid = t["problem_id"], int(t["trajectory_id"])
        ratings = []
        for step_id in range(len(steps)):
            m = judge_df[
                (judge_df["problem_id"] == pid)
                & (judge_df["trajectory_id"] == tid)
                & (judge_df["step_id"] == step_id)
            ]
            if len(m) and not pd.isna(m.iloc[0]["rating"]):
                ratings.append(float(m.iloc[0]["rating"]))
            else:
                ratings.append(3.0)
        feats = trajectory_to_features(steps, ratings)
        label = int(t["correct"])
        traj_steps[(pid, tid)] = steps
        traj_ratings[(pid, tid)] = ratings
        traj_labels[(pid, tid)] = label
        for step_id, fv in enumerate(feats):
            rows_X.append(fv)
            rows_y.append(label)
            audit.append({"problem_id": pid, "trajectory_id": tid, "step_id": step_id, "correct": label, "rating": ratings[step_id]})
    return (
        np.stack(rows_X),
        np.array(rows_y, dtype=np.int32),
        pd.DataFrame(audit),
        traj_steps,
        traj_ratings,
        traj_labels,
    )


def _split(audit, holdout_frac, rng):
    unique = audit[["problem_id", "trajectory_id"]].drop_duplicates().reset_index(drop=True)
    idx = np.arange(len(unique))
    rng.shuffle(idx)
    cut = int(len(idx) * (1 - holdout_frac))
    train_keys = unique.iloc[idx[:cut]]
    val_keys = unique.iloc[idx[cut:]]
    train_mask = audit.merge(train_keys, on=["problem_id", "trajectory_id"], how="inner").index
    val_mask = audit.merge(val_keys, on=["problem_id", "trajectory_id"], how="inner").index
    return train_mask, val_mask, train_keys, val_keys


# ----------------------------------------------------------------------------
# Ablation 1: threshold sweep
# ----------------------------------------------------------------------------


def ablation_threshold_sweep(cal, traj_steps, traj_ratings, traj_labels, keys, out_path):
    thresholds = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    rows = []
    for tau in thresholds:
        per = []
        for _, k in keys.iterrows():
            key = (k["problem_id"], int(k["trajectory_id"]))
            steps = traj_steps[key]
            ratings = traj_ratings[key]
            d = retrospective_stop(cal, steps, ratings, threshold=tau)
            per.append({"correct": traj_labels[key], "early": d.stable_prediction, "saved": d.tokens_saved_ratio})
        df = pd.DataFrame(per)
        rows.append({
            "threshold": tau,
            "n_early": int(df["early"].sum()),
            "early_rate": float(df["early"].mean()),
            "mean_savings": float(df["saved"].mean()),
            "savings_when_correct": float(df[df["correct"] == 1]["saved"].mean()),
            "savings_when_incorrect": float(df[df["correct"] == 0]["saved"].mean()),
            "accuracy": float(df["correct"].mean()),
        })
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


# ----------------------------------------------------------------------------
# Ablation 2: calibration on vs off
# ----------------------------------------------------------------------------


class UncalibratedLR:
    """LR-only, no isotonic post-hoc. Used as the calibration-off baseline."""

    def __init__(self):
        from sklearn.linear_model import LogisticRegression
        self.lr = LogisticRegression(max_iter=1000, class_weight="balanced")

    def fit(self, X, y):
        self.lr.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.lr.predict_proba(X)[:, 1]


def ablation_calibration(X_train, y_train, X_val, y_val, out_path):
    # Calibrated
    cal = Calibrator().fit(X_train, y_train)
    cal_probs_val = cal.predict_proba(X_val)
    cal_ece = _expected_calibration_error(y_val.astype(float), cal_probs_val)
    cal_brier = _brier(y_val.astype(float), cal_probs_val)

    # Uncalibrated
    raw = UncalibratedLR().fit(X_train, y_train)
    raw_probs_val = raw.predict_proba(X_val)
    raw_ece = _expected_calibration_error(y_val.astype(float), raw_probs_val)
    raw_brier = _brier(y_val.astype(float), raw_probs_val)

    df = pd.DataFrame([
        {"variant": "calibrated (LR + Isotonic)", "ECE": cal_ece, "Brier": cal_brier},
        {"variant": "uncalibrated (LR only)", "ECE": raw_ece, "Brier": raw_brier},
    ])
    df.to_csv(out_path, index=False)
    return df


# ----------------------------------------------------------------------------
# Ablation 3: per-feature ablation (drop-one)
# ----------------------------------------------------------------------------


def ablation_feature_importance(X_train, y_train, X_val, y_val, out_path):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    rows = []
    base = LogisticRegression(max_iter=1000, class_weight="balanced")
    base.fit(X_train, y_train)
    base_auc = roc_auc_score(y_val, base.predict_proba(X_val)[:, 1])
    rows.append({"dropped_feature": "(none)", "val_auc": base_auc, "delta_vs_full": 0.0})

    for i, name in enumerate(FEATURE_NAMES):
        mask = [j for j in range(len(FEATURE_NAMES)) if j != i]
        m = LogisticRegression(max_iter=1000, class_weight="balanced")
        m.fit(X_train[:, mask], y_train)
        auc = roc_auc_score(y_val, m.predict_proba(X_val[:, mask])[:, 1])
        rows.append({
            "dropped_feature": name,
            "val_auc": auc,
            "delta_vs_full": auc - base_auc,
        })
    df = pd.DataFrame(rows).sort_values("delta_vs_full")
    df.to_csv(out_path, index=False)
    return df


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.trajectories} + {args.judgments}")
    traj_df = pd.read_parquet(args.trajectories)
    judge_df = pd.read_parquet(args.judgments)

    X, y, audit, traj_steps, traj_ratings, traj_labels = _build_dataset(traj_df, judge_df)
    train_mask, val_mask, train_keys, val_keys = _split(audit, args.holdout_frac, rng)
    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]

    # Fit the main calibrator on training split
    cal = Calibrator().fit(X_train, y_train, feature_names=FEATURE_NAMES)

    print("\n=== Ablation 1: Threshold sweep ===")
    t_df = ablation_threshold_sweep(
        cal, traj_steps, traj_ratings, traj_labels, val_keys,
        out_dir / "threshold_sweep.csv",
    )
    print(t_df.to_string(index=False))

    print("\n=== Ablation 2: Calibration on vs off ===")
    c_df = ablation_calibration(X_train, y_train, X_val, y_val, out_dir / "calibration_onoff.csv")
    print(c_df.to_string(index=False))

    print("\n=== Ablation 3: Feature importance (drop-one AUC) ===")
    f_df = ablation_feature_importance(X_train, y_train, X_val, y_val, out_dir / "feature_importance.csv")
    print(f_df.to_string(index=False))

    print(f"\n✅ All ablation results in {out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
