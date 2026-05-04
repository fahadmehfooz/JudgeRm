"""F6: Training-data scale ablation.

Train K17 (ensemble supervision, 3-layer MLP) at trajectory counts
{500, 1000, 2000, 3000, 4000, 4597}. Plot AUC vs n_traj.

Hypothesis: AUC plateaus around 1000-2000 trajectories. If so, we
report the plateau as evidence the recipe is data-efficient.

Outputs:
    experiments/ablation_data_scale.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
HS_NPY = ROOT / "data/raw/hidden_states_r1_1.5b.npy"
HS_IDX = ROOT / "data/raw/hidden_states_r1_1.5b_index.parquet"
TRAJ = ROOT / "data/raw/gsm8k_r1_10k.parquet"
ENS = ROOT / "data/raw/gsm8k_r1_10k_ensemble.parquet"
OUT_CSV = ROOT / "experiments/ablation_data_scale.csv"

SEED = 42
EPOCHS = 20
BATCH = 512
LR = 5e-5
MLP_DIM = 256
N_TRAJ_LIST = [500, 1000, 2000, 3000, 4000, 4597]


def build_labels_and_split(n_traj_cap: int):
    print(f"  building labels (cap={n_traj_cap})...", flush=True)
    hs = np.load(HS_NPY)
    idx = pd.read_parquet(HS_IDX)
    traj = pd.read_parquet(TRAJ)
    traj["correct"] = (
        traj["final_answer"].astype(str).str.strip()
        == traj["gold_answer"].astype(str).str.strip()
    ).astype(int)
    traj_correct = {
        (str(r["problem_id"]), int(r["trajectory_id"])): int(r["correct"])
        for _, r in traj.iterrows()
    }

    ens_df = pd.read_parquet(ENS).dropna(subset=["mean_score"])
    ens_map = {
        (str(r["problem_id"]), int(r["trajectory_id"]), int(r["step_id"])): float(r["mean_score"])
        for _, r in ens_df.iterrows()
    }

    labels = np.zeros(len(idx), dtype=np.float32)
    for i, r in idx.iterrows():
        key = (str(r["problem_id"]), int(r["trajectory_id"]), int(r["step_id"]))
        labels[i] = ens_map.get(key, traj_correct.get(
            (str(r["problem_id"]), int(r["trajectory_id"])), 0.0
        ))

    rng = np.random.default_rng(SEED)
    unique = idx[["problem_id", "trajectory_id"]].drop_duplicates().reset_index(drop=True)
    indices = np.arange(len(unique))
    rng.shuffle(indices)
    cut = int(len(indices) * 0.8)
    val_keys = set(
        (str(unique.iloc[i]["problem_id"]), int(unique.iloc[i]["trajectory_id"]))
        for i in indices[cut:]
    )
    train_pool = [
        (str(unique.iloc[i]["problem_id"]), int(unique.iloc[i]["trajectory_id"]))
        for i in indices[:cut]
    ]
    # cap training set
    train_keys = set(train_pool[:n_traj_cap]) if n_traj_cap < len(train_pool) else set(train_pool)
    train_mask = np.array([
        (str(r["problem_id"]), int(r["trajectory_id"])) in train_keys
        for _, r in idx.iterrows()
    ])
    val_mask = np.array([
        (str(r["problem_id"]), int(r["trajectory_id"])) in val_keys
        for _, r in idx.iterrows()
    ])
    print(f"    train rows: {train_mask.sum()}, val rows: {val_mask.sum()}", flush=True)
    return hs, labels, train_mask, val_mask, idx, traj_correct


def train_one(hs, labels, tr_m, va_m, idx, traj_correct, n_traj):
    import torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score

    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    h = hs.shape[1]
    X = torch.from_numpy(hs.astype(np.float32)).to(device)
    y = torch.from_numpy(labels).to(device)
    X_tr = X[tr_m]; y_tr = y[tr_m]
    X_va = X[va_m]; y_va = y[va_m]

    net = nn.Sequential(
        nn.Linear(h, MLP_DIM), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(MLP_DIM, MLP_DIM), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(MLP_DIM, 1),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    val_idx = idx[va_m].reset_index(drop=True)
    val_traj_label = np.array([
        traj_correct.get((str(r["problem_id"]), int(r["trajectory_id"])), 0)
        for _, r in val_idx.iterrows()
    ], dtype=np.int32)
    y_va_np = y_va.cpu().numpy()
    y_va_bin = (y_va_np >= 0.5).astype(int)
    best_lab = 0.0; best_traj = 0.0
    n_tr = X_tr.shape[0]
    for ep in range(EPOCHS):
        perm = torch.randperm(n_tr)
        net.train()
        for i in range(0, n_tr, BATCH):
            b = perm[i:i + BATCH]
            logits = net(X_tr[b]).squeeze(-1)
            loss = loss_fn(logits, y_tr[b])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(net(X_va).squeeze(-1)).cpu().numpy()
        try:
            a_lab = float(roc_auc_score(y_va_bin, p_va)) if len(np.unique(y_va_bin)) > 1 else float("nan")
            a_traj = float(roc_auc_score(val_traj_label, p_va)) if len(np.unique(val_traj_label)) > 1 else float("nan")
        except Exception:
            a_lab = a_traj = float("nan")
        if not np.isnan(a_lab) and a_lab > best_lab: best_lab = a_lab
        if not np.isnan(a_traj) and a_traj > best_traj: best_traj = a_traj
    return {"n_traj": n_traj, "best_auc_label_bin": best_lab, "best_auc_traj_correct": best_traj}


def main() -> int:
    rows = []
    for n in N_TRAJ_LIST:
        print(f"\n=== n_traj = {n} ===", flush=True)
        t0 = time.time()
        hs, labels, tr_m, va_m, idx, tc = build_labels_and_split(n)
        m = train_one(hs, labels, tr_m, va_m, idx, tc, n)
        m["seconds"] = time.time() - t0
        rows.append(m)
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
        print(f"  n={n}: AUC(label_bin)={m['best_auc_label_bin']:.4f} "
              f"AUC(traj)={m['best_auc_traj_correct']:.4f} "
              f"({m['seconds']:.0f}s)", flush=True)
    print(f"\n✅ wrote {OUT_CSV.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
