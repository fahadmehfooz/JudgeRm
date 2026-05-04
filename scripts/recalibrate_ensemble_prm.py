"""Temperature-rescale the ensemble-supervised PRM probabilities to spread
them across [0,1], then re-run threshold sweep. Tests R17's hypothesis
that recalibration would unlock the controller.

Method:
  1. Load ensemble PRM (best seed).
  2. Get train-set predictions and trajectory-correctness labels.
  3. Fit temperature parameter T such that softmax(logits/T) minimizes BCE
     against trajectory correctness.
  4. Apply T at inference: probs = sigmoid((logit - bias) / T).
  5. Re-run threshold sweep and compare.

Outputs:
    experiments/threshold_sweep_ensemble_recalibrated.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "data/raw/gsm8k_r1_10k.parquet"
HS_NPY = ROOT / "data/raw/hidden_states_r1_1.5b.npy"
HS_IDX = ROOT / "data/raw/hidden_states_r1_1.5b_index.parquet"
CKPT = ROOT / "checkpoints/hidden_state_prm_ensemble/seed_45.pt"  # best AUC

THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
LIVE_RECONSTRUCTION_RATE = 0.46
SEED = 42


def load_logits():
    """Load ensemble PRM and produce (logits, train/val masks, traj-level labels)."""
    import torch
    import torch.nn as nn

    obj = torch.load(CKPT, map_location="cpu", weights_only=True)
    net = nn.Sequential(
        nn.Linear(obj["hidden_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(obj["mlp_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(obj["mlp_dim"], 1),
    )
    net.load_state_dict(obj["state_dict"]); net.eval()

    hs_all = np.load(HS_NPY)
    idx_df = pd.read_parquet(HS_IDX)
    print(f"  {len(idx_df)} steps, hidden_dim={hs_all.shape[1]}")

    with torch.no_grad():
        logits = net(torch.from_numpy(hs_all.astype(np.float32))).squeeze(-1).numpy()

    # trajectory-correctness labels (binary)
    traj = pd.read_parquet(TRAJ)
    traj["correct"] = (traj["final_answer"].astype(str).str.strip()
                       == traj["gold_answer"].astype(str).str.strip()).astype(int)
    correct_map = {(str(r["problem_id"]), int(r["trajectory_id"])): int(r["correct"])
                   for _, r in traj.iterrows()}
    labels = np.array([
        correct_map.get((str(r["problem_id"]), int(r["trajectory_id"])), 0)
        for _, r in idx_df.iterrows()
    ])

    # train/val split (same seed=42 as K9 training)
    rng = np.random.default_rng(SEED)
    keys = traj[["problem_id", "trajectory_id"]].drop_duplicates().reset_index(drop=True)
    perm = np.arange(len(keys)); rng.shuffle(perm)
    cut = int(len(perm) * 0.8)
    train_keys = set((str(keys.iloc[i]["problem_id"]), int(keys.iloc[i]["trajectory_id"]))
                     for i in perm[:cut])
    train_mask = np.array([
        (str(r["problem_id"]), int(r["trajectory_id"])) in train_keys
        for _, r in idx_df.iterrows()
    ])
    val_mask = ~train_mask
    return logits, labels, train_mask, val_mask, idx_df


def fit_temperature(logits: np.ndarray, labels: np.ndarray, max_iter: int = 200) -> tuple[float, float]:
    """Fit T and bias b to minimize BCE: sigmoid((logit - b) / T) ≈ y."""
    import torch
    import torch.nn as nn
    import torch.optim as optim

    x = torch.from_numpy(logits.astype(np.float32))
    y = torch.from_numpy(labels.astype(np.float32))
    T = nn.Parameter(torch.tensor(1.0))
    b = nn.Parameter(torch.tensor(0.0))
    opt = optim.LBFGS([T, b], lr=0.1, max_iter=max_iter)
    loss_fn = nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        scaled = (x - b) / T.clamp(min=1e-3)
        loss = loss_fn(scaled, y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(T.item()), float(b.item())


def eval_controller(logits: np.ndarray, idx_df: pd.DataFrame, T: float, b: float) -> pd.DataFrame:
    """Run controller threshold sweep using calibrated probs."""
    probs = 1 / (1 + np.exp(-((logits - b) / max(T, 1e-3))))

    # Build per-traj rows
    by_traj: dict = {}
    for i, r in idx_df.iterrows():
        key = (str(r["problem_id"]), int(r["trajectory_id"]))
        by_traj.setdefault(key, []).append((int(r["step_id"]), int(i)))
    for k in by_traj: by_traj[k].sort()

    traj = pd.read_parquet(TRAJ)
    traj["correct"] = (traj["final_answer"].astype(str).str.strip()
                       == traj["gold_answer"].astype(str).str.strip()).astype(int)
    correct_map = {(str(r["problem_id"]), int(r["trajectory_id"])): int(r["correct"])
                   for _, r in traj.iterrows()}

    rows = []
    for _, t in traj.iterrows():
        steps = list(t["steps"])
        if not steps: continue
        pid, tid = str(t["problem_id"]), int(t["trajectory_id"])
        if (pid, tid) not in by_traj: continue
        n = len(steps)
        ps = np.zeros(n)
        present = np.zeros(n, dtype=bool)
        for sid, ridx in by_traj[(pid, tid)]:
            if 0 <= sid < n:
                ps[sid] = probs[ridx]; present[sid] = True
        for i in range(n):
            if not present[i]:
                left = i - 1
                while left >= 0 and not present[left]: left -= 1
                if left >= 0: ps[i] = ps[left]
                else:
                    right = i + 1
                    while right < n and not present[right]: right += 1
                    if right < n: ps[i] = ps[right]
        cum = np.cumsum([len(s) for s in steps]).astype(int)
        total = int(cum[-1])
        for tau in THRESHOLDS:
            stop = n
            for i in range(n):
                w = ps[i:i+2]
                if len(w) < 2: continue
                if (w >= tau).all():
                    stop = i + 2; break
            stop = min(stop, n)
            tokens_before = int(cum[stop-1]) if stop > 0 else 0
            stopped = stop < n
            rows.append({
                "tau": tau, "stopped": stopped,
                "tokens_charged": tokens_before if stopped else total,
                "total_chars": total,
                "correct": correct_map.get((pid, tid), 0),
            })
    df = pd.DataFrame(rows)

    summary = []
    for tau, grp in df.groupby("tau"):
        n = len(grp); n_stop = int(grp["stopped"].sum())
        stopped = grp[grp["stopped"]]; unstopped = grp[~grp["stopped"]]
        full_acc = float(grp["correct"].mean())
        correct_unstop = int(unstopped["correct"].sum())
        correct_stop = int(stopped["correct"].sum())
        acc_real = (correct_stop * LIVE_RECONSTRUCTION_RATE + correct_unstop) / n
        summary.append({
            "tau": tau, "n_stopped": n_stop,
            "frac_stopped": n_stop / n,
            "tokens_used_frac": float(grp["tokens_charged"].mean() / max(grp["total_chars"].mean(), 1)),
            "tokens_saved_overall": 1 - float(grp["tokens_charged"].mean() / max(grp["total_chars"].mean(), 1)),
            "acc_full": full_acc,
            "acc_on_stopped": float(stopped["correct"].mean()) if len(stopped) else float("nan"),
            "acc_realistic_46pct": acc_real,
        })
    return pd.DataFrame(summary)


def main() -> int:
    print("Loading ensemble PRM logits...")
    logits, labels, train_mask, val_mask, idx_df = load_logits()
    print(f"  train: {train_mask.sum()}, val: {val_mask.sum()}")
    print(f"  logits range: [{logits.min():.3f}, {logits.max():.3f}]")
    print(f"  raw probs range: [{1/(1+np.exp(-logits.min())):.3f}, "
          f"{1/(1+np.exp(-logits.max())):.3f}]")

    print("\nFitting temperature on train split (binary trajectory-correctness)...")
    T, b = fit_temperature(logits[train_mask], labels[train_mask])
    print(f"  T = {T:.3f}, bias = {b:.3f}")

    raw_val_probs = 1 / (1 + np.exp(-logits[val_mask]))
    cal_val_probs = 1 / (1 + np.exp(-((logits[val_mask] - b) / max(T, 1e-3))))
    print(f"  raw val probs:   mean={raw_val_probs.mean():.3f}  std={raw_val_probs.std():.3f}")
    print(f"  cal val probs:   mean={cal_val_probs.mean():.3f}  std={cal_val_probs.std():.3f}")

    print("\nRunning controller eval with recalibrated probs...")
    summary = eval_controller(logits, idx_df, T, b)
    summary.to_csv(ROOT / "experiments/threshold_sweep_ensemble_recalibrated.csv", index=False)

    print()
    print("=" * 90)
    print(f"ENSEMBLE PRM CONTROLLER — RECALIBRATED (T={T:.3f}, b={b:.3f})")
    print("=" * 90)
    print("τ      n_stop  tokens_used  acc_full  acc_stop   tokens_saved_overall  acc_real(46%)")
    for _, r in summary.iterrows():
        print(f"  {r['tau']:.2f}  {int(r['n_stopped']):>4}    "
              f"{100*r['tokens_used_frac']:5.1f}%      "
              f"{100*r['acc_full']:5.1f}%   {100*r['acc_on_stopped']:5.1f}%      "
              f"{100*r['tokens_saved_overall']:5.1f}%               "
              f"{100*r['acc_realistic_46pct']:5.1f}%")
    print(f"\n✅ Wrote experiments/threshold_sweep_ensemble_recalibrated.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
