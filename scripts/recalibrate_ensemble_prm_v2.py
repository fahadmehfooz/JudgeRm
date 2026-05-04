"""T2: Fix R17 ensemble PRM controller — try per-quantile isotonic and
two-stage retraining. Goal: ensemble HS-PRM dominates MC HS-PRM on the
controller, not just on AUC.

The Day-3 recalibrator fit a single (T, b) affine. Result: probs compressed
even further (mean 0.844 → 0.765, std 0.177 → 0.101). Threshold sweep
worse than MC PRM at every τ.

Two strategies tried here:
  1. **Per-quantile isotonic on logits → trajectory-correctness**: a
     monotonic non-parametric mapping; 10-bin spline. Should expand the
     high-confidence tail.
  2. **Two-stage fine-tune**: freeze the ensemble-supervised body; train a
     fresh single-linear head on (last hidden of body) → binary
     trajectory correctness with BCEWithLogits. Same architecture, just
     retargeted from soft ensemble labels to hard trajectory labels.

Both run on the same train/val split as the K9/K17 trainings (seed=42,
80/20 trajectory-disjoint).

Outputs:
    experiments/threshold_sweep_ensemble_v2.csv  (both variants)
    experiments/recalibration_v2_summary.json
    checkpoints/hidden_state_prm_ensemble_recal/seed_45_isotonic.joblib
    checkpoints/hidden_state_prm_ensemble_recal/seed_45_twostage.pt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "data/raw/gsm8k_r1_10k.parquet"
HS_NPY = ROOT / "data/raw/hidden_states_r1_1.5b.npy"
HS_IDX = ROOT / "data/raw/hidden_states_r1_1.5b_index.parquet"
CKPT = ROOT / "checkpoints/hidden_state_prm_ensemble/seed_45.pt"
OUT_CKPT_DIR = ROOT / "checkpoints/hidden_state_prm_ensemble_recal"
OUT_CKPT_DIR.mkdir(exist_ok=True, parents=True)

THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
LIVE_RECONSTRUCTION_RATE = 0.46
SEED = 42


def load_body_and_logits():
    """Load ensemble PRM checkpoint, run forward over all hidden states,
    return (logits, body, last_layer_features) plus train/val masks and
    binary trajectory labels.
    """
    import torch
    import torch.nn as nn

    obj = torch.load(CKPT, map_location="cpu", weights_only=True)
    hidden_dim, mlp_dim = obj["hidden_dim"], obj["mlp_dim"]
    # Same architecture as train_hidden_state_prm — split body / head.
    body = nn.Sequential(
        nn.Linear(hidden_dim, mlp_dim), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(mlp_dim, mlp_dim), nn.GELU(), nn.Dropout(0.1),
    )
    head = nn.Linear(mlp_dim, 1)
    full = nn.Sequential(*body, head)
    full.load_state_dict(obj["state_dict"])
    full.eval()
    body.eval()
    head.eval()

    hs_all = np.load(HS_NPY)
    idx_df = pd.read_parquet(HS_IDX)

    # Forward in chunks (kept in float32 on CPU; small enough)
    logits_list = []
    feat_list = []
    bs = 8192
    with torch.no_grad():
        for i in range(0, len(hs_all), bs):
            x = torch.from_numpy(hs_all[i:i + bs].astype(np.float32))
            f = body(x)
            l = head(f).squeeze(-1)
            feat_list.append(f.numpy())
            logits_list.append(l.numpy())
    logits = np.concatenate(logits_list)
    feats = np.concatenate(feat_list)

    # Trajectory-level binary labels
    traj = pd.read_parquet(TRAJ)
    traj["correct"] = (traj["final_answer"].astype(str).str.strip()
                       == traj["gold_answer"].astype(str).str.strip()).astype(int)
    correct_map = {(str(r["problem_id"]), int(r["trajectory_id"])): int(r["correct"])
                   for _, r in traj.iterrows()}
    labels = np.array([
        correct_map.get((str(r["problem_id"]), int(r["trajectory_id"])), 0)
        for _, r in idx_df.iterrows()
    ])

    # Train/val split (same seed=42 as K17)
    rng = np.random.default_rng(SEED)
    keys = traj[["problem_id", "trajectory_id"]].drop_duplicates().reset_index(drop=True)
    perm = np.arange(len(keys)); rng.shuffle(perm)
    cut = int(len(perm) * 0.8)
    train_keys = set(
        (str(keys.iloc[i]["problem_id"]), int(keys.iloc[i]["trajectory_id"]))
        for i in perm[:cut]
    )
    train_mask = np.array([
        (str(r["problem_id"]), int(r["trajectory_id"])) in train_keys
        for _, r in idx_df.iterrows()
    ])
    val_mask = ~train_mask
    return logits, feats, labels, train_mask, val_mask, idx_df, body, head


def fit_isotonic(logits_train: np.ndarray, labels_train: np.ndarray):
    """Per-quantile isotonic regression: P(correct | logit) monotone in logit."""
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(logits_train, labels_train.astype(float))
    return iso


def fit_two_stage(feats_train, labels_train, feats_val, labels_val,
                  mlp_dim: int, epochs: int = 30, lr: float = 1e-3):
    """Fresh single-Linear head on top of frozen ensemble-PRM body features."""
    import torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score

    head = nn.Linear(mlp_dim, 1)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    Xtr = torch.from_numpy(feats_train.astype(np.float32))
    ytr = torch.from_numpy(labels_train.astype(np.float32))
    Xva = torch.from_numpy(feats_val.astype(np.float32))
    yva = torch.from_numpy(labels_val.astype(np.float32))

    bs = 1024
    best_auc, best_state = -1.0, None
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(Xtr))
        losses = []
        for i in range(0, len(Xtr), bs):
            sel = perm[i:i + bs]
            logits = head(Xtr[sel]).squeeze(-1)
            loss = loss_fn(logits, ytr[sel])
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        head.eval()
        with torch.no_grad():
            val_logits = head(Xva).squeeze(-1).numpy()
        auc = roc_auc_score(yva.numpy(), val_logits)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, best_auc


def eval_controller(probs: np.ndarray, idx_df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Run controller threshold sweep using calibrated probs aligned with idx_df."""
    by_traj: dict = {}
    for r in idx_df.itertuples():
        key = (str(r.problem_id), int(r.trajectory_id))
        by_traj.setdefault(key, []).append((int(r.step_id), int(r.row_idx)))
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
                w = ps[i:i + 2]
                if len(w) < 2: continue
                if (w >= tau).all():
                    stop = i + 2; break
            stop = min(stop, n)
            tokens_before = int(cum[stop - 1]) if stop > 0 else 0
            stopped = stop < n
            rows.append({
                "label": label, "tau": tau, "stopped": stopped,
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
        c_unstop = int(unstopped["correct"].sum())
        c_stop = int(stopped["correct"].sum())
        acc_real = (c_stop * LIVE_RECONSTRUCTION_RATE + c_unstop) / n
        summary.append({
            "label": label, "tau": tau, "n_stopped": n_stop,
            "frac_stopped": n_stop / n,
            "tokens_used_frac": float(grp["tokens_charged"].mean()
                                      / max(grp["total_chars"].mean(), 1)),
            "tokens_saved_overall": 1 - float(grp["tokens_charged"].mean()
                                              / max(grp["total_chars"].mean(), 1)),
            "acc_full": full_acc,
            "acc_on_stopped": float(stopped["correct"].mean()) if len(stopped) else float("nan"),
            "acc_realistic_46pct": acc_real,
        })
    return pd.DataFrame(summary)


def main() -> int:
    import joblib
    import torch
    from sklearn.metrics import roc_auc_score

    print("Loading body, head, hidden states, labels...")
    logits, feats, labels, train_mask, val_mask, idx_df, body, head = load_body_and_logits()
    print(f"  total rows: {len(logits)}, train: {train_mask.sum()}, val: {val_mask.sum()}")
    print(f"  raw logit range: [{logits.min():.2f}, {logits.max():.2f}]")
    raw_probs = 1 / (1 + np.exp(-logits))
    print(f"  raw prob mean={raw_probs.mean():.3f}  std={raw_probs.std():.3f}")
    print(f"  baseline AUC (binary traj label): "
          f"{roc_auc_score(labels[val_mask], raw_probs[val_mask]):.4f}")

    summaries = {}

    # ---------------- Variant A: per-quantile isotonic ----------------
    print("\n=== Variant A: per-quantile isotonic on logits ===")
    iso = fit_isotonic(logits[train_mask], labels[train_mask])
    iso_probs = iso.predict(logits)
    print(f"  iso prob mean={iso_probs.mean():.3f}  std={iso_probs.std():.3f}")
    print(f"  iso val AUC: {roc_auc_score(labels[val_mask], iso_probs[val_mask]):.4f}")
    iso_path = OUT_CKPT_DIR / "seed_45_isotonic.joblib"
    joblib.dump(iso, iso_path)
    print(f"  saved {iso_path.name}")
    sweep_iso = eval_controller(iso_probs, idx_df, "isotonic")
    summaries["isotonic"] = sweep_iso

    # ---------------- Variant B: two-stage binary head ----------------
    print("\n=== Variant B: two-stage binary head fine-tune ===")
    mlp_dim = head.in_features
    new_head, ts_auc = fit_two_stage(
        feats[train_mask], labels[train_mask],
        feats[val_mask], labels[val_mask],
        mlp_dim=mlp_dim, epochs=30, lr=1e-3,
    )
    print(f"  two-stage val AUC: {ts_auc:.4f}")
    with torch.no_grad():
        ts_logits = new_head(torch.from_numpy(feats.astype(np.float32))).squeeze(-1).numpy()
    ts_probs = 1 / (1 + np.exp(-ts_logits))
    print(f"  two-stage prob mean={ts_probs.mean():.3f}  std={ts_probs.std():.3f}")
    ts_path = OUT_CKPT_DIR / "seed_45_twostage.pt"
    torch.save({
        "state_dict": new_head.state_dict(),
        "in_features": mlp_dim,
        "source_body_ckpt": str(CKPT.name),
    }, ts_path)
    print(f"  saved {ts_path.name}")
    sweep_ts = eval_controller(ts_probs, idx_df, "twostage")
    summaries["twostage"] = sweep_ts

    # ---------------- Combined CSV ----------------
    out_csv = ROOT / "experiments/threshold_sweep_ensemble_v2.csv"
    pd.concat([sweep_iso, sweep_ts], ignore_index=True).to_csv(out_csv, index=False)
    print(f"\n✅ wrote {out_csv}")

    # Summary JSON for headline
    out_summary = {}
    for label, sw in summaries.items():
        out_summary[label] = {
            f"tau={r['tau']:.2f}": {
                "frac_stopped": float(r["frac_stopped"]),
                "tokens_saved_overall": float(r["tokens_saved_overall"]),
                "acc_on_stopped": float(r["acc_on_stopped"]),
                "acc_realistic_46pct": float(r["acc_realistic_46pct"]),
            }
            for _, r in sw.iterrows()
        }
    out_json = ROOT / "experiments/recalibration_v2_summary.json"
    out_json.write_text(json.dumps(out_summary, indent=2))
    print(f"✅ wrote {out_json}")

    # ---------------- Print comparison ----------------
    for label, sw in summaries.items():
        print()
        print("=" * 90)
        print(f"  ENSEMBLE PRM CONTROLLER — {label.upper()}")
        print("=" * 90)
        print("τ      n_stop   tokens_saved   acc_stop   acc_real(46%)")
        for _, r in sw.iterrows():
            acc_stop_str = f"{100 * r['acc_on_stopped']:5.1f}%" if not np.isnan(r['acc_on_stopped']) else "  n/a"
            print(f"  {r['tau']:.2f}  {int(r['n_stopped']):>4}    "
                  f"{100 * r['tokens_saved_overall']:5.1f}%        "
                  f"{acc_stop_str}    "
                  f"{100 * r['acc_realistic_46pct']:5.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
