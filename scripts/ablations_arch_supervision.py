"""P2.12: Architecture + supervision-granularity ablations on the headline
hidden-state PRM (K17 ensemble at last layer, full 4,597 traj).

Two ablations:

  (A) MLP depth: {2-layer (linear-act-linear), 3-layer (default), 4-layer}
      with mlp_dim=256, ensemble supervision, seed 42, 20 epochs.

  (B) Supervision granularity: traj-level-only / MC-only / ensemble-only
      (= K17) / MC+ensemble combined. Default architecture (3-layer 256).

Single seed for compute economy. The headline 5-seed CIs already exist for
default arch + ensemble supervision (R17), so we only need to confirm
*relative* ordering.

Outputs:
    experiments/ablation_arch_depth.csv
    experiments/ablation_supervision.csv
"""
from __future__ import annotations

import json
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
MC = ROOT / "data/raw/step_labels_mc.parquet"
CKPT_DIR = ROOT / "checkpoints/_p2_ablations"
CKPT_DIR.mkdir(exist_ok=True, parents=True)
OUT_ARCH = ROOT / "experiments/ablation_arch_depth.csv"
OUT_SUP = ROOT / "experiments/ablation_supervision.csv"

SEED = 42
EPOCHS = 20
# Match the published-headline hyperparams used in
# scripts/train_hidden_state_prm{,_ensemble}.sh: batch 512, lr 5e-5.
# Earlier (256, 1e-4) was unstable on the ensemble-continuous targets.
BATCH = 512
LR = 5e-5
MLP_DIM = 256


def build_labels_and_split(use_mc: bool, use_ens: bool):
    """Return (hs, labels, train_mask, val_mask)."""
    print(f"Loading hs / index / traj...", flush=True)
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

    mc_map = {}
    if use_mc and MC.exists():
        mc_df = pd.read_parquet(MC)
        if "mc_label" in mc_df.columns:
            mc_map = {
                (str(r["problem_id"]), int(r["trajectory_id"]), int(r["step_id"])): float(r["mc_label"])
                for _, r in mc_df.iterrows()
            }

    ens_map = {}
    if use_ens and ENS.exists():
        ens_df = pd.read_parquet(ENS)
        ens_col = "mean_score" if "mean_score" in ens_df.columns else None
        if ens_col:
            ens_df_clean = ens_df.dropna(subset=[ens_col])
            ens_map = {
                (str(r["problem_id"]), int(r["trajectory_id"]), int(r["step_id"])): float(r[ens_col])
                for _, r in ens_df_clean.iterrows()
            }

    labels = np.zeros(len(idx), dtype=np.float32)
    mc_cov = ens_cov = traj_cov = 0
    for i, r in idx.iterrows():
        key = (str(r["problem_id"]), int(r["trajectory_id"]), int(r["step_id"]))
        if key in mc_map:
            labels[i] = mc_map[key]; mc_cov += 1
        elif key in ens_map:
            labels[i] = ens_map[key]; ens_cov += 1
        else:
            labels[i] = traj_correct.get((str(r["problem_id"]), int(r["trajectory_id"])), 0)
            traj_cov += 1
    print(f"  label coverage: MC={mc_cov} ({100*mc_cov/len(idx):.1f}%), "
          f"ens={ens_cov} ({100*ens_cov/len(idx):.1f}%), "
          f"traj-fallback={traj_cov} ({100*traj_cov/len(idx):.1f}%)",
          flush=True)

    rng = np.random.default_rng(SEED)
    unique = idx[["problem_id", "trajectory_id"]].drop_duplicates().reset_index(drop=True)
    indices = np.arange(len(unique))
    rng.shuffle(indices)
    cut = int(len(indices) * 0.8)
    train_keys = set(
        (str(unique.iloc[i]["problem_id"]), int(unique.iloc[i]["trajectory_id"]))
        for i in indices[:cut]
    )
    train_mask = np.array([
        (str(r["problem_id"]), int(r["trajectory_id"])) in train_keys
        for _, r in idx.iterrows()
    ])
    val_mask = ~train_mask
    print(f"  train rows: {train_mask.sum()}, val rows: {val_mask.sum()}", flush=True)
    return hs, labels, train_mask, val_mask, idx, traj_correct


def build_mlp(hidden_dim: int, mlp_dim: int, depth: int):
    """depth = number of Linear layers in the MLP."""
    import torch
    import torch.nn as nn
    if depth == 2:
        return nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(mlp_dim, 1),
        )
    if depth == 3:
        return nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(mlp_dim, mlp_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(mlp_dim, 1),
        )
    if depth == 4:
        return nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(mlp_dim, mlp_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(mlp_dim, mlp_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(mlp_dim, 1),
        )
    raise ValueError(depth)


def train_one(hs: np.ndarray, labels: np.ndarray, train_mask, val_mask,
              idx, traj_correct, depth: int = 3, tag: str = "") -> dict:
    """Train and return TWO val AUCs:

      - `auc_vs_label_binarized`: ranks step rows against the binarized
        training target (y_va >= 0.5). This is the metric the published
        R13 / R17 numbers report ("best_val_auc"), and it measures how
        well the head fits its own supervision target.

      - `auc_vs_traj_correct`: ranks step rows against the binary
        trajectory-correctness label inherited onto every step row. This
        is the metric that matters for the apples-to-apples comparison
        against Math-Shepherd (R19) and for trajectory-ranking utility.
    """
    import torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score

    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    hidden_dim = hs.shape[1]
    X = torch.from_numpy(hs.astype(np.float32)).to(device)
    y = torch.from_numpy(labels).to(device)
    X_tr = X[train_mask]; y_tr = y[train_mask]
    X_va = X[val_mask];  y_va = y[val_mask]

    net = build_mlp(hidden_dim, MLP_DIM, depth).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    n_tr = X_tr.shape[0]
    best_auc_lab = 0.0; best_auc_traj = 0.0; best_epoch_lab = 0
    val_idx = idx[val_mask].reset_index(drop=True)
    val_traj_label = np.array([
        traj_correct.get((str(r["problem_id"]), int(r["trajectory_id"])), 0)
        for _, r in val_idx.iterrows()
    ], dtype=np.int32)
    y_va_np = y_va.cpu().numpy()
    y_va_bin = (y_va_np >= 0.5).astype(int)

    for epoch in range(EPOCHS):
        perm = torch.randperm(n_tr)
        net.train()
        running = 0.0
        for i in range(0, n_tr, BATCH):
            b = perm[i:i + BATCH]
            logits = net(X_tr[b]).squeeze(-1)
            loss = loss_fn(logits, y_tr[b])
            opt.zero_grad(); loss.backward(); opt.step()
            running += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(net(X_va).squeeze(-1)).cpu().numpy()
        try:
            auc_lab = float(roc_auc_score(y_va_bin, p_va)) if len(np.unique(y_va_bin)) > 1 else float("nan")
        except Exception:
            auc_lab = float("nan")
        try:
            auc_traj = float(roc_auc_score(val_traj_label, p_va)) if len(np.unique(val_traj_label)) > 1 else float("nan")
        except Exception:
            auc_traj = float("nan")
        if not np.isnan(auc_lab) and auc_lab > best_auc_lab:
            best_auc_lab = auc_lab; best_epoch_lab = epoch
        if not np.isnan(auc_traj) and auc_traj > best_auc_traj:
            best_auc_traj = auc_traj
        if (epoch + 1) % 5 == 0:
            print(f"    [{tag}] epoch {epoch+1}/{EPOCHS} loss={running/n_tr:.4f} "
                  f"auc_lab={auc_lab:.4f} auc_traj={auc_traj:.4f}",
                  flush=True)
    return {
        "tag": tag, "depth": depth,
        "best_val_auc_label_binarized": best_auc_lab,
        "best_val_auc_traj_correct": best_auc_traj,
        "best_epoch": best_epoch_lab,
    }


def main() -> int:
    # ============================================
    # (A) ARCH DEPTH ABLATION (ensemble supervision, default)
    # ============================================
    print("\n" + "=" * 70, flush=True)
    print("ABLATION (A) — MLP depth (ensemble supervision, seed=42, 20ep)",
          flush=True)
    print("=" * 70, flush=True)

    hs, labels, tr_m, va_m, idx_df, traj_correct = build_labels_and_split(
        use_mc=False, use_ens=True
    )

    rows_arch = []
    for depth in [2, 3, 4]:
        t0 = time.time()
        m = train_one(hs, labels, tr_m, va_m, idx_df, traj_correct,
                      depth=depth, tag=f"depth_{depth}")
        m["seconds"] = time.time() - t0
        rows_arch.append(m)
        pd.DataFrame(rows_arch).to_csv(OUT_ARCH, index=False)
        print(f"  depth={depth}: AUC(label_bin)={m['best_val_auc_label_binarized']:.4f} "
              f"AUC(traj)={m['best_val_auc_traj_correct']:.4f} "
              f"({m['seconds']:.0f}s)", flush=True)

    # ============================================
    # (B) SUPERVISION GRANULARITY ABLATION (default arch)
    # ============================================
    print("\n" + "=" * 70, flush=True)
    print("ABLATION (B) — supervision granularity (depth=3, seed=42)",
          flush=True)
    print("=" * 70, flush=True)

    rows_sup = []
    for tag, use_mc, use_ens in [
        ("traj_only", False, False),    # only trajectory-level fallback
        ("mc_only", True, False),       # K9-style
        ("ensemble_only", False, True), # K17-style
        ("mc_plus_ensemble", True, True),  # combined (MC priority, ensemble fills)
    ]:
        print(f"\n  >>> tag={tag}, use_mc={use_mc}, use_ens={use_ens}",
              flush=True)
        hs2, labels2, tr_m2, va_m2, idx_df2, traj_correct2 = build_labels_and_split(
            use_mc=use_mc, use_ens=use_ens
        )
        t0 = time.time()
        m = train_one(hs2, labels2, tr_m2, va_m2, idx_df2, traj_correct2,
                      depth=3, tag=tag)
        m["seconds"] = time.time() - t0
        m["use_mc"] = use_mc
        m["use_ens"] = use_ens
        rows_sup.append(m)
        pd.DataFrame(rows_sup).to_csv(OUT_SUP, index=False)
        print(f"  {tag}: AUC(label_bin)={m['best_val_auc_label_binarized']:.4f} "
              f"AUC(traj)={m['best_val_auc_traj_correct']:.4f} "
              f"({m['seconds']:.0f}s)", flush=True)

    print("\n" + "=" * 70, flush=True)
    print("DONE — summary", flush=True)
    print("=" * 70, flush=True)
    print("\nDEPTH ABLATION:", flush=True)
    for r in rows_arch:
        print(f"  depth={r['depth']}: "
              f"AUC(label_bin)={r['best_val_auc_label_binarized']:.4f} "
              f"AUC(traj)={r['best_val_auc_traj_correct']:.4f}", flush=True)
    print("\nSUPERVISION ABLATION:", flush=True)
    for r in rows_sup:
        print(f"  {r['tag']:>20}: "
              f"AUC(label_bin)={r['best_val_auc_label_binarized']:.4f} "
              f"AUC(traj)={r['best_val_auc_traj_correct']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
