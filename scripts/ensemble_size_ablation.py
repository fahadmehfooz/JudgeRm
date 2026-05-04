"""T4: Ensemble-size ablation. Train HS-PRM on label subsets:
{Q}, {L}, {M}, {Q,L}, {Q,M}, {L,M}, {Q,L,M}. All on the SAME 666-traj
subset where all 3 judges are present. Three seeds per subset.

Outputs:
    experiments/ensemble_size_ablation.csv  (per-(seed, subset) val AUC)
    experiments/ensemble_size_ablation_summary.csv  (mean ± std per subset)
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
ENS = ROOT / "data/raw/gsm8k_r1_10k_ensemble.parquet"
HS_NPY = ROOT / "data/raw/hidden_states_r1_1.5b.npy"
HS_IDX = ROOT / "data/raw/hidden_states_r1_1.5b_index.parquet"
TRAJ = ROOT / "data/raw/gsm8k_r1_10k.parquet"
TMP_DIR = ROOT / "data/raw/_t4_subsets"
TMP_DIR.mkdir(exist_ok=True, parents=True)

JUDGES = ["qwen", "llama", "mistral"]
SEEDS = [42, 43, 44]
EPOCHS = 15
BATCH_SIZE = 256


def build_subset_parquets():
    """For each non-empty subset of judges, write a per-step ensemble parquet
    with `mean_score` = mean of selected judges' scores. Restricted to the
    666 traj where all 3 judges are present (apples-to-apples)."""
    e = pd.read_parquet(ENS)
    full3 = e.dropna(subset=["qwen_score", "llama_score", "mistral_score"]).copy()
    print(f"  {len(full3)} step rows on the 666-traj all-3-judges subset")
    # Restrict to the 666 unique trajectories
    keys = full3[["problem_id", "trajectory_id"]].drop_duplicates()
    print(f"  {len(keys)} unique trajectories")
    out = {}
    for r in range(1, 4):
        for combo in combinations(JUDGES, r):
            cols = [f"{j}_score" for j in combo]
            sub = full3[["problem_id", "trajectory_id", "step_id"] + cols].copy()
            sub["mean_score"] = sub[cols].mean(axis=1)
            label = "_".join(combo)
            path = TMP_DIR / f"ens_{label}.parquet"
            sub.to_parquet(path, index=False)
            out[label] = path
    return out, keys


def main() -> int:
    from judgerm.hidden_state_prm import train_hidden_state_prm

    print(f"Building per-subset ensemble parquets (writing to {TMP_DIR})...")
    subsets, keys_666 = build_subset_parquets()

    # Build a 666-traj-only TRAJ parquet so the trainer's split + label maps
    # only see the 666 traj — keeps the comparison fair.
    traj_full = pd.read_parquet(TRAJ)
    keyset = set(zip(keys_666["problem_id"].astype(str),
                     keys_666["trajectory_id"].astype(int)))
    traj_666 = traj_full[
        traj_full.apply(lambda r: (str(r["problem_id"]), int(r["trajectory_id"])) in keyset, axis=1)
    ].reset_index(drop=True)
    traj_666_path = TMP_DIR / "traj_666.parquet"
    traj_666.to_parquet(traj_666_path, index=False)
    print(f"  wrote {traj_666_path.name}: {len(traj_666)} traj")

    # Pre-filter hidden states + index to those 666 traj for speed
    idx_full = pd.read_parquet(HS_IDX)
    idx_666 = idx_full[
        idx_full.apply(lambda r: (str(r["problem_id"]), int(r["trajectory_id"])) in keyset, axis=1)
    ].reset_index(drop=True)
    hs_full = np.load(HS_NPY)
    hs_666 = hs_full[idx_666["row_idx"].astype(int).values]
    # row_idx must be re-numbered to match the new (smaller) hs file
    idx_666 = idx_666.copy()
    idx_666["row_idx"] = np.arange(len(idx_666))
    hs_666_path = TMP_DIR / "hs_666.npy"
    idx_666_path = TMP_DIR / "hs_666_index.parquet"
    np.save(hs_666_path, hs_666)
    idx_666.to_parquet(idx_666_path, index=False)
    print(f"  wrote hs_666.npy: {hs_666.shape}")

    # Reload existing checkpoint AUCs from log (if present) for resume
    existing_csv = ROOT / "experiments/ensemble_size_ablation.csv"
    rows = []
    if existing_csv.exists():
        try:
            prior = pd.read_csv(existing_csv)
            rows = prior.to_dict("records")
            print(f"  resume: loaded {len(rows)} prior runs from {existing_csv.name}")
        except Exception:
            pass
    done_keys = {(str(r["label"]), int(r["seed"])) for r in rows}
    ckpt_dir = ROOT / "checkpoints/_t4_ensemble_size"
    ckpt_dir.mkdir(exist_ok=True, parents=True)

    for label, ens_path in subsets.items():
        for seed in SEEDS:
            ckpt = ckpt_dir / f"{label}_seed{seed}.pt"
            if (label, seed) in done_keys:
                print(f"  skip {label} seed={seed} (in CSV)")
                continue
            if ckpt.exists():
                # Read AUC from a probe forward pass — cheaper to retrain at this scale.
                # If we still have a saved CSV row we'd skip; otherwise re-train.
                pass
            print(f"\n=== {label} (seed {seed}) ===")
            try:
                metrics = train_hidden_state_prm(
                    hs_npy=hs_666_path,
                    index_parquet=idx_666_path,
                    traj_parquet=traj_666_path,
                    mc_labels_parquet=None,
                    out_ckpt=ckpt,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    lr=1e-4,
                    mlp_dim=256,
                    seed=seed,
                    ensemble_parquet=ens_path,
                )
            except Exception as e:
                print(f"  !! ERROR {label} seed={seed}: {type(e).__name__}: {e} — skipping")
                continue
            rows.append({
                "label": label,
                "n_judges": label.count("_") + 1,
                "judges": label,
                "seed": seed,
                "val_auc": metrics["best_val_auc"],
            })
            # Incrementally write so we never lose progress
            pd.DataFrame(rows).to_csv(existing_csv, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "experiments/ensemble_size_ablation.csv", index=False)
    summary = df.groupby(["label", "n_judges"], as_index=False)["val_auc"].agg(["mean", "std"])
    summary = summary.reset_index()
    summary.columns = ["label", "n_judges", "auc_mean", "auc_std"]
    summary = summary.sort_values(["n_judges", "auc_mean"])
    summary.to_csv(ROOT / "experiments/ensemble_size_ablation_summary.csv", index=False)
    print("\n" + "=" * 70)
    print("Ensemble-size ablation summary")
    print("=" * 70)
    for _, r in summary.iterrows():
        print(f"  {r['label']:>20}  (n_judges={int(r['n_judges'])})  "
              f"AUC = {r['auc_mean']:.4f} ± {r['auc_std']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
