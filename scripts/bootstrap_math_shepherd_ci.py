"""P1.6: Bootstrap CI for the Math-Shepherd baseline AUC + JudgeRM K17 head AUC
on the same R1-1.5B val split. Closes the reviewer concern that R19 compares
a 5-seed mean (0.8969 ± 0.0024) to a single point estimate (0.7238).

Bootstrap unit = TRAJECTORY (not step row), so resampling respects the natural
grouping. n=500 bootstraps. 95% CI = empirical [2.5, 97.5] percentile.

For K17 PRM scores: load the existing saved val-split predictions if present;
otherwise re-score the val split with all 5 ensemble seed checkpoints.

Outputs:
    experiments/bootstrap_math_shepherd_ci.csv  (per-bootstrap AUCs)
    experiments/bootstrap_math_shepherd_ci.json (CI summary)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MS_CSV = ROOT / "experiments/math_shepherd_baseline.csv"
HS_NPY = ROOT / "data/raw/hidden_states_r1_1.5b.npy"
HS_IDX = ROOT / "data/raw/hidden_states_r1_1.5b_index.parquet"
ENS_CKPT_DIR = ROOT / "checkpoints/hidden_state_prm_ensemble"
OUT_CSV = ROOT / "experiments/bootstrap_math_shepherd_ci.csv"
OUT_JSON = ROOT / "experiments/bootstrap_math_shepherd_ci.json"

N_BOOT = 500
SEED = 42


def auc(y_true, y_score):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def load_k17_scores_on_val(traj_ids_present: set) -> pd.DataFrame:
    """Score the val split with all 5 ensemble PRM seeds; return per-step
    DataFrame {problem_id, trajectory_id, step_id, k17_p_correct_seed_42..46}.

    The K17 head is an MLP on R1-1.5B last-layer hidden states (extracted
    in K2). Val split is determined by the same seed-42 trajectory-disjoint
    80/20 used in K9/K17 training (see judgerm/hidden_state_prm.py).
    """
    import torch
    import torch.nn as nn

    print(f"  loading hs index from {HS_IDX.name}...", flush=True)
    idx_df = pd.read_parquet(HS_IDX)
    print(f"  hs index shape: {idx_df.shape}", flush=True)
    print(f"  hs index cols: {idx_df.columns.tolist()}", flush=True)

    print(f"  mmap-loading hs npy from {HS_NPY.name}...", flush=True)
    hs = np.load(HS_NPY, mmap_mode="r")
    print(f"  hs shape: {hs.shape}, dtype: {hs.dtype}", flush=True)

    # restrict to (problem_id, trajectory_id) pairs present in MS baseline
    # (so we score exactly the same val split)
    ms_keys = set(traj_ids_present)
    if "problem_id" in idx_df.columns and "trajectory_id" in idx_df.columns:
        keys_arr = list(zip(idx_df["problem_id"].astype(str),
                            idx_df["trajectory_id"].astype(int)))
    else:
        raise RuntimeError(f"unexpected hs_index columns: {idx_df.columns.tolist()}")
    mask = np.array([k in ms_keys for k in keys_arr])
    print(f"  masked-in {mask.sum()} / {len(mask)} step rows", flush=True)
    if mask.sum() == 0:
        raise RuntimeError("no overlap between MS val split and hs_index — investigate")

    sub_idx = idx_df[mask].reset_index(drop=True).copy()
    sub_hs = np.array(hs[mask], dtype=np.float32)
    print(f"  scoring {len(sub_idx)} rows with 5 K17 ensemble seeds...", flush=True)

    out_cols = {}
    for seed in [42, 43, 44, 45, 46]:
        ckpt = ENS_CKPT_DIR / f"seed_{seed}.pt"
        if not ckpt.exists():
            print(f"    SKIP seed {seed} — {ckpt.name} not found", flush=True)
            continue
        obj = torch.load(ckpt, map_location="cpu", weights_only=True)
        net = nn.Sequential(
            nn.Linear(obj["hidden_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(obj["mlp_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(obj["mlp_dim"], 1),
        )
        net.load_state_dict(obj["state_dict"]); net.eval()
        with torch.no_grad():
            x = torch.from_numpy(sub_hs)
            p = torch.sigmoid(net(x).squeeze(-1)).cpu().numpy()
        out_cols[f"k17_p_correct_seed_{seed}"] = p
        print(f"    seed {seed} done; mean(p)={p.mean():.3f}", flush=True)

    out_df = sub_idx.copy()
    for k, v in out_cols.items():
        out_df[k] = v
    return out_df


def main() -> int:
    print(f"Loading {MS_CSV.name}...", flush=True)
    ms = pd.read_csv(MS_CSV)
    print(f"  shape: {ms.shape}, cols: {ms.columns.tolist()}", flush=True)
    ms_traj_keys = set(zip(ms["problem_id"].astype(str), ms["trajectory_id"].astype(int)))
    print(f"  unique trajectories: {len(ms_traj_keys)}", flush=True)

    # K17 predictions on the same val rows
    k17 = load_k17_scores_on_val(ms_traj_keys)
    # Merge on (problem_id, trajectory_id, step_id)
    join_cols = ["problem_id", "trajectory_id", "step_id"]
    print(f"  K17 cols: {k17.columns.tolist()}", flush=True)

    # Make sure dtypes match for the join
    for c in join_cols:
        if c in k17.columns and c in ms.columns:
            try:
                k17[c] = k17[c].astype(ms[c].dtype)
            except Exception:
                pass

    merged = ms.merge(k17, on=join_cols, how="inner", validate="one_to_one")
    print(f"  merged shape: {merged.shape}", flush=True)
    if len(merged) < 0.8 * len(ms):
        print(f"  WARNING: merged size {len(merged)} much smaller than MS {len(ms)}",
              flush=True)

    # Trajectory-level aggregation for trajectory-correctness AUC
    seed_cols = [c for c in merged.columns if c.startswith("k17_p_correct_seed_")]
    agg_dict = {"ms_p_plus": "mean", "traj_correct": "first",
                "ens_mean_score": "mean"}
    for c in seed_cols:
        agg_dict[c] = "mean"
    traj_df = merged.groupby(["problem_id", "trajectory_id"]).agg(agg_dict).reset_index()
    print(f"  trajectory-level rows: {len(traj_df)}", flush=True)

    # Bootstrap on trajectories
    rng = np.random.default_rng(SEED)
    n_traj = len(traj_df)
    boot_rows = []
    print(f"\nBootstrapping (n_boot={N_BOOT}, n_traj={n_traj})...", flush=True)
    for b in range(N_BOOT):
        idx = rng.integers(0, n_traj, size=n_traj)
        sub = traj_df.iloc[idx]
        y = sub["traj_correct"].values
        row = {"boot": b,
               "auc_ms": auc(y, sub["ms_p_plus"].values)}
        for c in seed_cols:
            row[f"auc_{c}"] = auc(y, sub[c].values)
        if seed_cols:
            row["auc_k17_mean_of_seeds"] = auc(
                y, sub[seed_cols].values.mean(axis=1)
            )
        boot_rows.append(row)
        if (b + 1) % 100 == 0:
            print(f"  {b+1}/{N_BOOT} bootstraps done", flush=True)

    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(OUT_CSV, index=False)
    print(f"\n✅ wrote {OUT_CSV.name}", flush=True)

    # Compute CI summary
    auc_cols = [c for c in boot_df.columns if c.startswith("auc_")]
    summary = {"n_boot": int(N_BOOT), "n_traj": int(n_traj)}
    for c in auc_cols:
        v = boot_df[c].dropna()
        summary[c] = {
            "mean": float(v.mean()),
            "std": float(v.std()),
            "ci95_lo": float(np.percentile(v, 2.5)),
            "ci95_hi": float(np.percentile(v, 97.5)),
        }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"✅ wrote {OUT_JSON.name}", flush=True)

    print()
    print("=" * 80)
    print("BOOTSTRAP CI SUMMARY (trajectory-level, AUC vs traj_correct)")
    print("=" * 80)
    for c in auc_cols:
        s = summary[c]
        print(f"  {c:>40}  {s['mean']:.4f}  [{s['ci95_lo']:.4f}, {s['ci95_hi']:.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
