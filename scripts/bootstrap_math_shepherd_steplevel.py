"""P1.6 (extension): step-level bootstrap CI for Math-Shepherd vs K17 + K9.

The trajectory-level bootstrap (`bootstrap_math_shepherd_ci.csv`) showed
both heads are statistically tied at *trajectory-level* AUC on the
math-shepherd val subset (250 traj). The R19 paper claim of +17.3pp uses
*step-level* AUC (4,539 step rows scored against the step's inherited
trajectory label). This script does the apples-to-apples step-level
bootstrap.

For each of n_boot=500:
  - resample step rows with replacement (4,539-row distribution)
  - compute step-level AUC for each scoring head
  - record CI

Heads compared:
  - Math-Shepherd-Mistral-7B (ms_p_plus)
  - K17 ensemble (5 seeds + mean)
  - K9 MC (5 seeds + mean)

Outputs:
    experiments/bootstrap_math_shepherd_steplevel_ci.csv
    experiments/bootstrap_math_shepherd_steplevel_ci.json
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
ENS_DIR = ROOT / "checkpoints/hidden_state_prm_ensemble"
MC_DIR = ROOT / "checkpoints/hidden_state_prm"
OUT_CSV = ROOT / "experiments/bootstrap_math_shepherd_steplevel_ci.csv"
OUT_JSON = ROOT / "experiments/bootstrap_math_shepherd_steplevel_ci.json"

N_BOOT = 500
SEED = 42


def auc(y_true, y_score):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def score_with_seeds(hs_sub: np.ndarray, ckpt_dir: Path, label: str) -> dict:
    """Return {seed: per-row probabilities} for all 5 ensemble seeds."""
    import torch, torch.nn as nn
    out = {}
    for seed in [42, 43, 44, 45, 46]:
        ckpt = ckpt_dir / f"seed_{seed}.pt"
        if not ckpt.exists():
            print(f"    skip {label} seed {seed}", flush=True)
            continue
        obj = torch.load(ckpt, map_location="cpu", weights_only=True)
        net = nn.Sequential(
            nn.Linear(obj["hidden_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(obj["mlp_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(obj["mlp_dim"], 1),
        )
        net.load_state_dict(obj["state_dict"]); net.eval()
        with torch.no_grad():
            x = torch.from_numpy(hs_sub.astype(np.float32))
            out[seed] = torch.sigmoid(net(x).squeeze(-1)).cpu().numpy()
        print(f"    {label} seed {seed}: mean(p)={out[seed].mean():.3f}",
              flush=True)
    return out


def main() -> int:
    print("Loading math-shepherd CSV...", flush=True)
    ms = pd.read_csv(MS_CSV)
    print(f"  shape: {ms.shape}", flush=True)

    print("Loading hs index + npy...", flush=True)
    idx = pd.read_parquet(HS_IDX)
    hs = np.load(HS_NPY, mmap_mode="r")

    # Restrict to the math-shepherd val rows
    ms_keys = set(zip(ms["problem_id"].astype(str),
                      ms["trajectory_id"].astype(int),
                      ms["step_id"].astype(int)))
    keys_arr = list(zip(idx["problem_id"].astype(str),
                        idx["trajectory_id"].astype(int),
                        idx["step_id"].astype(int)))
    mask = np.array([k in ms_keys for k in keys_arr])
    print(f"  masked-in {mask.sum()} / {len(mask)} step rows", flush=True)

    sub_idx = idx[mask].reset_index(drop=True)
    sub_hs = np.array(hs[mask], dtype=np.float32)
    print(f"  scoring {len(sub_idx)} rows with K17 + K9 seeds...",
          flush=True)
    k17 = score_with_seeds(sub_hs, ENS_DIR, "K17")
    k9 = score_with_seeds(sub_hs, MC_DIR, "K9")

    # Merge MS row labels into the sub_idx
    df = sub_idx.merge(
        ms[["problem_id", "trajectory_id", "step_id", "ms_p_plus", "traj_correct"]],
        on=["problem_id", "trajectory_id", "step_id"], how="inner",
        validate="one_to_one",
    )
    # Build score array per head — align by sub_idx order, then merge filtered df
    # Easier: build a mapping
    full_keys = list(zip(sub_idx["problem_id"].astype(str),
                         sub_idx["trajectory_id"].astype(int),
                         sub_idx["step_id"].astype(int)))
    pos_in_sub = {k: i for i, k in enumerate(full_keys)}
    df_keys = list(zip(df["problem_id"].astype(str),
                       df["trajectory_id"].astype(int),
                       df["step_id"].astype(int)))
    pos_arr = np.array([pos_in_sub[k] for k in df_keys])

    # Build numpy arrays of scores aligned with df rows
    score_arrays = {"ms_p_plus": df["ms_p_plus"].values}
    for s, p in k17.items():
        score_arrays[f"k17_seed_{s}"] = p[pos_arr]
    for s, p in k9.items():
        score_arrays[f"k9_seed_{s}"] = p[pos_arr]
    if k17:
        score_arrays["k17_mean_of_seeds"] = np.mean(
            [score_arrays[f"k17_seed_{s}"] for s in k17.keys()], axis=0
        )
    if k9:
        score_arrays["k9_mean_of_seeds"] = np.mean(
            [score_arrays[f"k9_seed_{s}"] for s in k9.keys()], axis=0
        )

    y = df["traj_correct"].values
    print(f"\n=== POINT-ESTIMATE STEP-LEVEL AUCs ON FULL n={len(df)} ===",
          flush=True)
    for name, p in score_arrays.items():
        print(f"  {name:>30}: {auc(y, p):.4f}", flush=True)

    # Bootstrap on step rows
    rng = np.random.default_rng(SEED)
    n = len(df)
    boot_rows = []
    print(f"\nBootstrapping (n_boot={N_BOOT}, n_step_rows={n})...", flush=True)
    for b in range(N_BOOT):
        idxs = rng.integers(0, n, size=n)
        yb = y[idxs]
        row = {"boot": b}
        for name, p in score_arrays.items():
            row[f"auc_{name}"] = auc(yb, p[idxs])
        boot_rows.append(row)
        if (b + 1) % 100 == 0:
            print(f"  {b+1}/{N_BOOT}", flush=True)

    bdf = pd.DataFrame(boot_rows)
    bdf.to_csv(OUT_CSV, index=False)
    print(f"\n✅ wrote {OUT_CSV.name}", flush=True)

    summary = {"n_boot": N_BOOT, "n_step_rows": n}
    for c in [c for c in bdf.columns if c.startswith("auc_")]:
        v = bdf[c].dropna()
        summary[c] = {
            "mean": float(v.mean()),
            "std": float(v.std()),
            "ci95_lo": float(np.percentile(v, 2.5)),
            "ci95_hi": float(np.percentile(v, 97.5)),
        }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"✅ wrote {OUT_JSON.name}", flush=True)

    print()
    print("=" * 90)
    print("STEP-LEVEL BOOTSTRAP CIs (apples-to-apples for R19)")
    print("=" * 90)
    keys = ["auc_ms_p_plus", "auc_k17_mean_of_seeds", "auc_k9_mean_of_seeds"]
    for k in keys:
        if k in summary:
            s = summary[k]
            print(f"  {k:>40}  {s['mean']:.4f}  [{s['ci95_lo']:.4f}, {s['ci95_hi']:.4f}]")
    if "auc_k17_mean_of_seeds" in summary and "auc_ms_p_plus" in summary:
        # Bootstrap delta
        delta = bdf["auc_k17_mean_of_seeds"] - bdf["auc_ms_p_plus"]
        print(f"\n  delta(K17 - MS) mean: {delta.mean():.4f}, "
              f"CI95 [{np.percentile(delta, 2.5):.4f}, "
              f"{np.percentile(delta, 97.5):.4f}]")
        delta_k9 = bdf["auc_k9_mean_of_seeds"] - bdf["auc_ms_p_plus"]
        print(f"  delta(K9  - MS) mean: {delta_k9.mean():.4f}, "
              f"CI95 [{np.percentile(delta_k9, 2.5):.4f}, "
              f"{np.percentile(delta_k9, 97.5):.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
