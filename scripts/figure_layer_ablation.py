"""Figure: layer ablation — AUC vs R1-1.5B layer index.

Output: paper/figs/fig_layer_ablation.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "experiments/layer_ablation.csv"
OUT = ROOT / "paper/figs/fig_layer_ablation.pdf"


def main() -> int:
    df = pd.read_csv(CSV).sort_values("layer")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["layer"], df["val_auc"], marker="o", linewidth=2, color="#3a78b5")
    ax.set_xlabel("R1-Distill-Qwen-1.5B transformer layer index")
    ax.set_ylabel("Hidden-state PRM val AUC (1 seed)")
    ax.set_title("Layer ablation: where does step-quality signal live?",
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xticks(df["layer"].tolist())
    for x, y in zip(df["layer"], df["val_auc"]):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
    plt.tight_layout()
    OUT.parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(OUT)
    print(f"✅ wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
