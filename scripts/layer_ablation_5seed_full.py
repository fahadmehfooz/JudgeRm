"""F7: 5-seed CI for ALL layers in the ablation (currently only 18 + 28
have 5-seed). Adds layers 6, 12, 24 with 5 seeds each.

The hidden states for all 5 layers are already extracted at
data/raw/_t6_layers/hs_layer_{6,12,18,24,28}.npy. We just retrain with
seeds {42, 43, 44, 45, 46} on the 3 missing layers.

Output: experiments/layer_ablation_multiseed.csv  (appends to existing)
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

# layers 18 and 28 are already in OUT_CSV. fill 6, 12, 24.
LAYERS_TODO = [6, 12, 24]
SEEDS = [42, 43, 44, 45, 46]


def main() -> int:
    from judgerm.hidden_state_prm import train_hidden_state_prm

    # Load existing CSV if present
    if OUT_CSV.exists():
        existing = pd.read_csv(OUT_CSV)
        rows = existing.to_dict(orient="records")
        print(f"  existing {len(rows)} rows in {OUT_CSV.name}", flush=True)
    else:
        rows = []

    for L in LAYERS_TODO:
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
    for L in sorted(df["layer"].unique()):
        sub = df[df["layer"] == L]["val_auc"].values
        summary[f"layer_{int(L)}"] = {
            "mean": float(sub.mean()),
            "std": float(sub.std()),
            "min": float(sub.min()),
            "max": float(sub.max()),
            "n_seeds": int(len(sub)),
        }
    OUT_JSON.write_text(json.dumps(summary, indent=2))

    print()
    print("=" * 60)
    print("LAYER ABLATION (full 5-seed CI)")
    print("=" * 60)
    print(f"{'layer':>6}  {'mean':>8}  {'std':>8}  {'range':>20}")
    for L in sorted(df["layer"].unique()):
        s = summary[f"layer_{int(L)}"]
        print(f"{int(L):>6}  {s['mean']:.4f}  {s['std']:.4f}  [{s['min']:.4f}, {s['max']:.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
