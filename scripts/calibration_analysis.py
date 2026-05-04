"""ECE / reliability analysis for the hidden-state PRM.

Compares calibration of:
  - LR + isotonic calibrator (existing baseline)
  - Hidden-state PRM (K9 winner, seed 42)

Computes Expected Calibration Error (ECE) and produces a reliability
diagram. Uses the same trajectory-disjoint val split that hidden_state_prm.py
uses for training (seed=42 → same 80/20 split).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from judgerm.calibration import Calibrator
from judgerm.features import trajectory_to_features

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "data/raw/gsm8k_r1_10k.parquet"
JUDGE = ROOT / "data/raw/gsm8k_r1_10k_qwen_judgments.parquet"
LR_CAL = ROOT / "checkpoints/calibrator_d1.joblib"
HS_NPY = ROOT / "data/raw/hidden_states_r1_1.5b.npy"
HS_IDX = ROOT / "data/raw/hidden_states_r1_1.5b_index.parquet"
HS_CKPT = ROOT / "checkpoints/hidden_state_prm/seed_42.pt"
SEED = 42
N_BINS = 15


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> tuple[float, list]:
    """Equal-width binning ECE."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_data = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if mask.sum() == 0:
            bin_data.append({"bin_lo": lo, "bin_hi": hi, "n": 0,
                             "mean_pred": np.nan, "frac_correct": np.nan})
            continue
        mean_pred = float(p[mask].mean())
        frac_correct = float(y[mask].mean())
        ece += (mask.sum() / len(p)) * abs(frac_correct - mean_pred)
        bin_data.append({"bin_lo": lo, "bin_hi": hi, "n": int(mask.sum()),
                         "mean_pred": mean_pred, "frac_correct": frac_correct})
    return float(ece), bin_data


def lr_predictions() -> tuple[np.ndarray, np.ndarray]:
    print("LR calibrator predictions...")
    traj = pd.read_parquet(TRAJ)
    judge = pd.read_parquet(JUDGE)
    cal = Calibrator.load(LR_CAL)

    rmap: dict = {}
    for r in judge.itertuples():
        if pd.isna(r.rating):
            continue
        key = (r.problem_id, int(r.trajectory_id))
        rmap.setdefault(key, []).append((int(r.step_id), float(r.rating)))
    for k in rmap:
        rmap[k].sort()
        rmap[k] = [v for _, v in rmap[k]]

    # Use seed=42 trajectory-disjoint split (matches K9)
    rng = np.random.default_rng(SEED)
    keys = traj[["problem_id", "trajectory_id"]].drop_duplicates().reset_index(drop=True)
    idx = np.arange(len(keys)); rng.shuffle(idx)
    cut = int(len(idx) * 0.8)
    val_keys = set((str(keys.iloc[i]["problem_id"]), int(keys.iloc[i]["trajectory_id"]))
                   for i in idx[cut:])

    probs, ys = [], []
    for _, t in traj.iterrows():
        key = (str(t["problem_id"]), int(t["trajectory_id"]))
        if key not in val_keys:
            continue
        steps = list(t["steps"])
        if not steps:
            continue
        ratings = rmap.get((t["problem_id"], int(t["trajectory_id"])), [3.0]*len(steps))
        if len(ratings) < len(steps):
            ratings += [3.0]*(len(steps)-len(ratings))
        else:
            ratings = ratings[:len(steps)]
        feats = trajectory_to_features(steps, ratings)
        p = cal.predict_proba(feats)
        y = int(str(t["final_answer"]).strip() == str(t["gold_answer"]).strip())
        probs.extend(p.tolist())
        ys.extend([y] * len(p))
    return np.array(probs), np.array(ys, dtype=int)


def hidden_state_predictions() -> tuple[np.ndarray, np.ndarray]:
    import torch
    import torch.nn as nn

    print("Hidden-state PRM predictions...")
    traj = pd.read_parquet(TRAJ)
    hs_all = np.load(HS_NPY)
    idx_df = pd.read_parquet(HS_IDX)

    obj = torch.load(HS_CKPT, map_location="cpu", weights_only=True)
    net = nn.Sequential(
        nn.Linear(obj["hidden_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(obj["mlp_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(obj["mlp_dim"], 1),
    )
    net.load_state_dict(obj["state_dict"])
    net.eval()

    rng = np.random.default_rng(SEED)
    keys = traj[["problem_id", "trajectory_id"]].drop_duplicates().reset_index(drop=True)
    idx = np.arange(len(keys)); rng.shuffle(idx)
    cut = int(len(idx) * 0.8)
    val_keys = set((str(keys.iloc[i]["problem_id"]), int(keys.iloc[i]["trajectory_id"]))
                   for i in idx[cut:])

    by_traj: dict = {}
    for r in idx_df.itertuples():
        key = (str(r.problem_id), int(r.trajectory_id))
        by_traj.setdefault(key, []).append((int(r.step_id), int(r.row_idx)))
    for k in by_traj:
        by_traj[k].sort()

    val_rows = []
    for key in val_keys:
        if key not in by_traj:
            continue
        for _, ridx in by_traj[key]:
            val_rows.append(ridx)
    val_hs = hs_all[val_rows]

    # Build labels (trajectory-correctness)
    traj["correct"] = (
        traj["final_answer"].astype(str).str.strip() == traj["gold_answer"].astype(str).str.strip()
    ).astype(int)
    traj_correct_map = {(str(r["problem_id"]), int(r["trajectory_id"])): int(r["correct"])
                        for _, r in traj.iterrows()}
    val_idx_df = idx_df.iloc[val_rows]
    ys = np.array([traj_correct_map.get((str(r["problem_id"]), int(r["trajectory_id"])), 0)
                   for _, r in val_idx_df.iterrows()])

    with torch.no_grad():
        x = torch.from_numpy(val_hs.astype(np.float32))
        probs = torch.sigmoid(net(x).squeeze(-1)).cpu().numpy()
    return probs, ys


def main() -> int:
    p_lr, y_lr = lr_predictions()
    print(f"  LR val rows: {len(p_lr)}, positive rate: {y_lr.mean():.3f}")
    ece_lr, bins_lr = expected_calibration_error(y_lr.astype(float), p_lr)

    p_hs, y_hs = hidden_state_predictions()
    print(f"  HS val rows: {len(p_hs)}, positive rate: {y_hs.mean():.3f}")
    ece_hs, bins_hs = expected_calibration_error(y_hs.astype(float), p_hs)

    summary = pd.DataFrame([
        {"variant": "LR + isotonic", "ECE": ece_lr, "n": len(p_lr)},
        {"variant": "Hidden-state PRM (seed 42)", "ECE": ece_hs, "n": len(p_hs)},
    ])
    summary.to_csv(ROOT / "experiments/calibration_ece.csv", index=False)
    print()
    print(summary.to_string(index=False))

    # Reliability diagram
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5, label="Perfect calibration")
    for label, bins, color in [("LR + isotonic", bins_lr, "#5D6D7E"),
                                ("Hidden-state PRM", bins_hs, "#27AE60")]:
        xs = [b["mean_pred"] for b in bins if not np.isnan(b["mean_pred"])]
        ys = [b["frac_correct"] for b in bins if not np.isnan(b["frac_correct"])]
        ws = [b["n"] for b in bins if not np.isnan(b["mean_pred"])]
        ax.plot(xs, ys, "o-", label=label, color=color, lw=2, markersize=6)
    ax.set_xlabel("Predicted P(correct)")
    ax.set_ylabel("Empirical fraction correct")
    ax.set_title(f"Reliability diagram on val split\nLR ECE={ece_lr:.4f}  |  HS-PRM ECE={ece_hs:.4f}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "paper/figs/fig_calibration_hidden_state.pdf")
    plt.close(fig)
    print(f"\n✅ Wrote experiments/calibration_ece.csv + paper/figs/fig_calibration_hidden_state.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
