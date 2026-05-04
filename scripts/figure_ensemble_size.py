"""Figure: ensemble size ablation (1/2/3 judges) AUC bar+error chart.

Output: paper/figs/fig_ensemble_size.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUM = ROOT / "experiments/ensemble_size_ablation_summary.csv"
OUT = ROOT / "paper/figs/fig_ensemble_size.pdf"


def main() -> int:
    df = pd.read_csv(SUM)
    order = df.sort_values(["n_judges", "auc_mean"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = {1: "#888", 2: "#3a78b5", 3: "#c0392b"}
    bar_colors = [colors[int(n)] for n in order["n_judges"]]
    xs = np.arange(len(order))
    ax.bar(xs, order["auc_mean"], yerr=order["auc_std"], capsize=4,
           color=bar_colors, edgecolor="black", linewidth=0.5)
    pretty_labels = order["label"].str.replace("_", "+\n")
    ax.set_xticks(xs); ax.set_xticklabels(pretty_labels, fontsize=8)
    ax.set_ylabel("Hidden-state PRM val AUC (3 seeds)")
    ax.set_title("Ensemble size ablation on the 666-traj all-3-judges subset",
                 fontsize=10)
    ax.set_ylim(0.83, 0.96)
    ax.grid(axis="y", alpha=0.3)
    # Group brackets
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=colors[1], lw=8, label="1 judge"),
               Line2D([0], [0], color=colors[2], lw=8, label="2 judges"),
               Line2D([0], [0], color=colors[3], lw=8, label="3 judges")]
    ax.legend(handles=handles, loc="lower right", fontsize=9)
    plt.tight_layout()
    OUT.parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(OUT)
    print(f"✅ wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
