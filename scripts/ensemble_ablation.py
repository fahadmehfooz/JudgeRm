"""Ensemble ablation: compare single-judge PRM vs 3-judge ensemble PRM.

Reads per-judge judgment parquets (Qwen, Llama, Mistral), merges them,
trains two calibrators (single-judge and ensemble), evaluates both on the
same held-out trajectories, and reports the comparison.

Usage:
    python scripts/ensemble_ablation.py \\
        --trajectories data/raw/gsm8k_r1_scaled.parquet \\
        --qwen data/raw/gsm8k_r1_judgments.parquet \\
        --llama data/raw/gsm8k_llama_judgments.parquet \\
        --mistral data/raw/gsm8k_mistral_judgments.parquet \\
        --output-dir experiments/ablations
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from judgerm.calibration import Calibrator
from judgerm.controller import retrospective_stop
from judgerm.features import FEATURE_NAMES, trajectory_to_features


ENSEMBLE_FEATURE_NAMES = [
    "qwen_rating", "llama_rating", "mistral_rating",
    "ensemble_mean", "ensemble_std", "max_rating", "min_rating",
    "step_idx", "step_len_chars", "step_len_tokens",
    "has_number", "has_equation", "position_fraction",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectories", required=True)
    p.add_argument("--qwen", required=True)
    p.add_argument("--llama", required=True)
    p.add_argument("--mistral", required=True)
    p.add_argument("--output-dir", default="experiments/ablations")
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--holdout-frac", type=float, default=0.2)
    return p.parse_args()


def _merge_judge_ratings(traj_df: pd.DataFrame, qwen_df: pd.DataFrame,
                        llama_df: pd.DataFrame, mistral_df: pd.DataFrame) -> dict:
    """Index ratings by (problem_id, trajectory_id, step_id) → dict of per-judge lists."""
    # Key every judgment frame by (pid, tid, sid)
    def _idx(df):
        return {(r.problem_id, int(r.trajectory_id), int(r.step_id)): r.rating
                for r in df.itertuples()}

    q = _idx(qwen_df)
    l = _idx(llama_df)
    m = _idx(mistral_df)

    merged = {}  # (pid, tid) → list of (q_rating, l_rating, m_rating) per step
    for _, t in traj_df.iterrows():
        pid = t["problem_id"]
        tid = int(t["trajectory_id"])
        n_steps = len(t["steps"])
        rows = []
        for step_id in range(n_steps):
            key = (pid, tid, step_id)
            qr = q.get(key)
            lr = l.get(key)
            mr = m.get(key)
            # Fallback neutral (3.0) if judge failed on that step
            qr = 3.0 if qr is None or pd.isna(qr) else float(qr)
            lr = 3.0 if lr is None or pd.isna(lr) else float(lr)
            mr = 3.0 if mr is None or pd.isna(mr) else float(mr)
            rows.append((qr, lr, mr))
        merged[(pid, tid)] = rows
    return merged


def _build_single_features(traj_df, ratings_by_traj, which: str) -> tuple:
    """Build feature matrix using only one judge. which in {qwen, llama, mistral}."""
    idx = {"qwen": 0, "llama": 1, "mistral": 2}[which]
    rows_X, rows_y = [], []
    audit = []
    for _, t in traj_df.iterrows():
        pid, tid = t["problem_id"], int(t["trajectory_id"])
        steps = list(t["steps"])
        trip = ratings_by_traj[(pid, tid)]
        ratings = [r[idx] for r in trip]
        feats = trajectory_to_features(steps, ratings)
        label = int(t["correct"])
        for sid, fv in enumerate(feats):
            rows_X.append(fv)
            rows_y.append(label)
            audit.append({"problem_id": pid, "trajectory_id": tid, "step_id": sid})
    return np.stack(rows_X), np.array(rows_y, dtype=np.int32), pd.DataFrame(audit)


def _build_ensemble_features(traj_df, ratings_by_traj) -> tuple:
    """Build feature matrix using ALL three judges + disagreement stats."""
    rows_X, rows_y = [], []
    audit = []
    for _, t in traj_df.iterrows():
        pid, tid = t["problem_id"], int(t["trajectory_id"])
        steps = list(t["steps"])
        trip = ratings_by_traj[(pid, tid)]  # list of (qr, lr, mr) per step
        label = int(t["correct"])
        n = len(steps)
        for sid, step in enumerate(steps):
            q, l, m = trip[sid]
            ratings_np = np.array([q, l, m])
            mean = float(ratings_np.mean())
            std = float(ratings_np.std())
            mx = float(ratings_np.max())
            mn = float(ratings_np.min())
            n_chars = len(step)
            n_tokens = len(step.split())
            has_num = int(any(c.isdigit() for c in step))
            has_eq = int(any(tok in step for tok in ("=", "\\boxed", "\\frac", "\\times", "\\div", "\\sqrt")))
            pos_frac = min(1.0, (sid + 1) / max(n, 1))
            fv = np.array(
                [q, l, m, mean, std, mx, mn, sid, n_chars, n_tokens, has_num, has_eq, pos_frac],
                dtype=np.float32,
            )
            rows_X.append(fv)
            rows_y.append(label)
            audit.append({"problem_id": pid, "trajectory_id": tid, "step_id": sid})
    return np.stack(rows_X), np.array(rows_y, dtype=np.int32), pd.DataFrame(audit)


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


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading...")
    traj_df = pd.read_parquet(args.trajectories)
    traj_df["correct"] = (
        traj_df["final_answer"].astype(str).str.strip()
        == traj_df["gold_answer"].astype(str).str.strip()
    )
    q_df = pd.read_parquet(args.qwen)
    l_df = pd.read_parquet(args.llama)
    m_df = pd.read_parquet(args.mistral)
    print(f"  {len(traj_df)} trajectories")
    print(f"  Qwen:    {len(q_df)} judgments")
    print(f"  Llama:   {len(l_df)} judgments")
    print(f"  Mistral: {len(m_df)} judgments")

    ratings_by_traj = _merge_judge_ratings(traj_df, q_df, l_df, m_df)

    # Use the same train/val split for all configs to ensure fairness
    _, _, audit_ref = _build_single_features(traj_df, ratings_by_traj, "qwen")
    train_mask, val_mask, _, _ = _split(audit_ref, args.holdout_frac, rng)

    results = []
    for which in ["qwen", "llama", "mistral"]:
        X, y, _ = _build_single_features(traj_df, ratings_by_traj, which)
        cal = Calibrator().fit(X[train_mask], y[train_mask])
        metrics = cal.evaluate(X[val_mask], y[val_mask])
        results.append({
            "config": f"single-judge ({which})",
            "ECE": metrics.ece,
            "Brier": metrics.brier,
            "AUC": metrics.auc,
            "n_val_steps": metrics.n,
        })

    # Ensemble
    X_ens, y_ens, _ = _build_ensemble_features(traj_df, ratings_by_traj)
    cal_ens = Calibrator().fit(
        X_ens[train_mask], y_ens[train_mask], feature_names=ENSEMBLE_FEATURE_NAMES
    )
    cal_ens.save(Path("checkpoints/calibrator_ensemble.joblib"))
    metrics_ens = cal_ens.evaluate(X_ens[val_mask], y_ens[val_mask])
    results.append({
        "config": "3-judge ensemble (Qwen + Llama + Mistral)",
        "ECE": metrics_ens.ece,
        "Brier": metrics_ens.brier,
        "AUC": metrics_ens.auc,
        "n_val_steps": metrics_ens.n,
    })

    df = pd.DataFrame(results)
    df.to_csv(out_dir / "ensemble_vs_single.csv", index=False)
    print("\n=== Ensemble vs Single-Judge Calibration ===")
    print(df.to_string(index=False))

    # Controller evaluation with the ensemble calibrator
    # We reuse the retrospective controller; features are ensemble-format, so we need
    # a custom loop that feeds the right features
    print("\n=== Controller with Ensemble Calibrator ===")
    val_keys = audit_ref.iloc[val_mask][["problem_id", "trajectory_id"]].drop_duplicates()

    # Need feature extraction per trajectory — inline it
    ens_rows = []
    for _, k in val_keys.iterrows():
        pid, tid = k["problem_id"], int(k["trajectory_id"])
        t = traj_df[(traj_df["problem_id"] == pid) & (traj_df["trajectory_id"] == tid)].iloc[0]
        steps = list(t["steps"])
        trip = ratings_by_traj[(pid, tid)]
        n = len(steps)

        # Build features the same way
        feats_list = []
        for sid, step in enumerate(steps):
            q, l, m = trip[sid]
            ratings_np = np.array([q, l, m])
            fv = np.array([
                q, l, m, ratings_np.mean(), ratings_np.std(), ratings_np.max(), ratings_np.min(),
                sid, len(step), len(step.split()),
                int(any(c.isdigit() for c in step)),
                int(any(tok in step for tok in ("=", "\\boxed", "\\frac", "\\times", "\\div", "\\sqrt"))),
                min(1.0, (sid + 1) / max(n, 1)),
            ], dtype=np.float32)
            feats_list.append(fv)
        feats_np = np.stack(feats_list)
        probs = cal_ens.predict_proba(feats_np)

        cum_chars = np.cumsum([len(s) for s in steps])
        total_chars = int(cum_chars[-1]) if len(cum_chars) else 0

        stop_idx = n
        for i in range(n):
            window = probs[i:i + 2]
            if len(window) < 2:
                continue
            if (window >= args.threshold).all():
                stop_idx = i + 2
                break
        stop_idx = min(stop_idx, n)
        tokens_before = int(cum_chars[stop_idx - 1]) if stop_idx > 0 else 0
        saved = 1 - (tokens_before / total_chars) if total_chars > 0 else 0.0

        ens_rows.append({
            "problem_id": pid,
            "trajectory_id": tid,
            "correct": bool(t["correct"]),
            "total_steps": n,
            "stopped_at_step": stop_idx,
            "tokens_saved_ratio": float(saved),
            "stopped_early": stop_idx < n,
        })

    ens_df = pd.DataFrame(ens_rows)
    ens_df.to_csv(out_dir / "ensemble_controller_eval.csv", index=False)

    print(f"  Trajectories (val): {len(ens_df)}")
    print(f"  Stopped early:      {int(ens_df['stopped_early'].sum())} "
          f"({100*ens_df['stopped_early'].mean():.1f}%)")
    print(f"  Mean tokens saved:  {100*ens_df['tokens_saved_ratio'].mean():.1f}%")
    print(f"  On correct:         {100*ens_df[ens_df['correct']]['tokens_saved_ratio'].mean():.1f}%")
    print(f"  On incorrect:       {100*ens_df[~ens_df['correct']]['tokens_saved_ratio'].mean():.1f}%")
    print(f"\n✅ Outputs → {out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
