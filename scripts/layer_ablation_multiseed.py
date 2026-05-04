"""P1.7a: 5-seed layer ablation for R22.

Original R22 was single-seed. The headline claim is "layer 18 peaks at AUC
0.8995, layer 28 dips to 0.8683." Reviewers will demand a CI on the dip.

This script reuses the already-extracted hidden states at
`data/raw/_t6_layers/hs_layer_{6,12,18,24,28}.npy` and re-trains a HS-PRM
head with seeds {42, 43, 44, 45, 46} on each layer.

Outputs:
    experiments/layer_ablation_multiseed.csv (per-(layer, seed) AUC)
    experiments/layer_ablation_multiseed_summary.json (per-layer mean ± std)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
HS_DIR = ROOT / "data/raw/_t6_layers"
CKPT_DIR = ROOT / "checkpoints/_t6_layers_multiseed"
CKPT_DIR.mkdir(exist_ok=True, parents=True)
ENS = ROOT / "data/raw/gsm8k_r1_10k_ensemble.parquet"
TRAJ = ROOT / "data/raw/gsm8k_r1_10k.parquet"
OUT_CSV = ROOT / "experiments/layer_ablation_multiseed.csv"
OUT_JSON = ROOT / "experiments/layer_ablation_multiseed_summary.json"

# R22 single-seed numbers: 6→0.8199, 12→0.8597, 18→0.8995 (peak),
# 24→0.8838, 28→0.8683. The headline contrast is layer 18 (peak) vs
# layer 28 (last) — that's the claim "step-quality signal is mid-network".
# 5 seeds on those two layers is enough to put a CI on the dip.
LAYERS = [18, 28]
SEEDS = [42, 43, 44, 45, 46]


def main() -> int:
    from judgerm.hidden_state_prm import train_hidden_state_prm

    rows = []
    for L in LAYERS:
        for seed in SEEDS:
            ckpt = CKPT_DIR / f"layer_{L}_seed_{seed}.pt"
            print(f"\n=== layer {L} seed {seed} ===", flush=True)
            metrics = train_hidden_state_prm(
                hs_npy=HS_DIR / f"hs_layer_{L}.npy",
                index_parquet=HS_DIR / "hs_layer_index.parquet",
                traj_parquet=TRAJ,
                mc_labels_parquet=None,
                out_ckpt=ckpt,
                epochs=15,
                batch_size=256,
                lr=1e-4,
                mlp_dim=256,
                seed=seed,
                ensemble_parquet=ENS,
            )
            rows.append({"layer": L, "seed": seed, "val_auc": metrics["best_val_auc"]})
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
            print(f"  -> AUC {metrics['best_val_auc']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    summary = {}
    for L in LAYERS:
        sub = df[df["layer"] == L]["val_auc"].values
        summary[f"layer_{L}"] = {
            "mean": float(sub.mean()),
            "std": float(sub.std()),
            "min": float(sub.min()),
            "max": float(sub.max()),
            "n_seeds": int(len(sub)),
        }
    OUT_JSON.write_text(json.dumps(summary, indent=2))

    print()
    print("=" * 60)
    print("LAYER ABLATION (5-seed CI)")
    print("=" * 60)
    print(f"{'layer':>6}  {'mean':>8}  {'std':>8}  {'range':>20}")
    for L in LAYERS:
        s = summary[f"layer_{L}"]
        print(f"{L:>6}  {s['mean']:.4f}  {s['std']:.4f}  [{s['min']:.4f}, {s['max']:.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
