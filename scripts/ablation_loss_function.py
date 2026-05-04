"""F8: Loss function ablation (BCE vs MSE on continuous targets).

The K17 head trains BCE-with-logits on continuous ensemble targets in [0,1].
A natural alternative is MSE on the (sigmoid) outputs against the same
targets. Compares whether the choice of loss affects the gap between the
intrinsic-fit AUC and the trajectory-correctness AUC.

Outputs:
    experiments/ablation_loss_function.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
HS_NPY = ROOT / "data/raw/hidden_states_r1_1.5b.npy"
HS_IDX = ROOT / "data/raw/hidden_states_r1_1.5b_index.parquet"
TRAJ = ROOT / "data/raw/gsm8k_r1_10k.parquet"
ENS = ROOT / "data/raw/gsm8k_r1_10k_ensemble.parquet"
OUT_CSV = ROOT / "experiments/ablation_loss_function.csv"

SEED = 42
EPOCHS = 20
BATCH = 512
LR = 5e-5
MLP_DIM = 256


def build():
    print("  loading...", flush=True)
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
    train_keys = set(
        (str(unique.iloc[i]["problem_id"]), int(unique.iloc[i]["trajectory_id"]))
        for i in indices[:cut]
    )
    tr_m = np.array([
        (str(r["problem_id"]), int(r["trajectory_id"])) in train_keys
        for _, r in idx.iterrows()
    ])
    va_m = ~tr_m
    return hs, labels, tr_m, va_m, idx, traj_correct


def train_one(hs, labels, tr_m, va_m, idx, traj_correct, loss_name: str):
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
    if loss_name == "bce":
        loss_fn = nn.BCEWithLogitsLoss()
        def fwd(xb, yb):
            logits = net(xb).squeeze(-1)
            return loss_fn(logits, yb)
    elif loss_name == "mse":
        def fwd(xb, yb):
            probs = torch.sigmoid(net(xb).squeeze(-1))
            return ((probs - yb) ** 2).mean()
    elif loss_name == "huber":
        h_loss = nn.HuberLoss(delta=0.1)
        def fwd(xb, yb):
            probs = torch.sigmoid(net(xb).squeeze(-1))
            return h_loss(probs, yb)
    else:
        raise ValueError(loss_name)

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
            loss = fwd(X_tr[b], y_tr[b])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(net(X_va).squeeze(-1)).cpu().numpy()
        try:
            a_lab = float(roc_auc_score(y_va_bin, p_va))
            a_traj = float(roc_auc_score(val_traj_label, p_va))
        except Exception:
            a_lab = a_traj = float("nan")
        if not np.isnan(a_lab) and a_lab > best_lab: best_lab = a_lab
        if not np.isnan(a_traj) and a_traj > best_traj: best_traj = a_traj
    return {"loss": loss_name, "best_auc_label_bin": best_lab, "best_auc_traj_correct": best_traj}


def main() -> int:
    hs, labels, tr_m, va_m, idx, tc = build()
    rows = []
    for loss_name in ["bce", "mse", "huber"]:
        print(f"\n=== loss = {loss_name} ===", flush=True)
        t0 = time.time()
        m = train_one(hs, labels, tr_m, va_m, idx, tc, loss_name)
        m["seconds"] = time.time() - t0
        rows.append(m)
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
        print(f"  loss={loss_name}: AUC(label_bin)={m['best_auc_label_bin']:.4f} "
              f"AUC(traj)={m['best_auc_traj_correct']:.4f} "
              f"({m['seconds']:.0f}s)", flush=True)
    print(f"\n✅ wrote {OUT_CSV.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
