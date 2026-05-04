"""K16 figure — small open evaluator on big reasoners.

Compares the K9 hidden-state PRM (trained on R1-Distill-Qwen-1.5B) applied
to itself vs Qwen3-32B vs GPT-OSS-120B trajectories. Shows that the small
evaluator generalises upward across model families.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT = ROOT / "paper/figs/fig_k16_cross_reasoner_controller.pdf"

# Data sources
sources = {
    "R1-1.5B (in-dist)": EXP / "matched_difficulty_pareto_hidden_state.csv",
    "Qwen3-32B (n=500)": EXP / "cross_reasoner_hs_prm_v2.csv",
    "GPT-OSS-120B (n=380)": EXP / "cross_reasoner_hs_prm_gptoss.csv",
}
colors = {"R1-1.5B (in-dist)": "#2E86C1",
          "Qwen3-32B (n=500)": "#27AE60",
          "GPT-OSS-120B (n=380)": "#E67E22"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

for name, path in sources.items():
    df = pd.read_csv(path)
    if "frac_tokens_used_vs_full" in df.columns:
        # threshold_sweep_hidden_state.csv format
        x = df["frac_tokens_used_vs_full"] * 100
        y_acc = df["acc_optimistic_reconstruct"] * 100
        y_stop = df["frac_stopped"] * 100
        tau_col = "tau"
    else:
        # cross_reasoner_hs_prm.csv format
        x = df["tokens_used_frac"] * 100
        y_acc = df["acc_on_stopped"] * 100
        y_stop = df["frac_stopped"] * 100
        tau_col = "tau"

    ax1.plot(x, y_acc, "o-", label=name, color=colors[name], lw=2, markersize=6)
    ax2.plot(df[tau_col], y_stop, "s-", label=name, color=colors[name], lw=2, markersize=6)

ax1.set_xlabel("Mean tokens used (% of full trajectory)")
ax1.set_ylabel("Accuracy on stopped subset (%)")
ax1.set_title("Same K9 PRM, three different reasoners\n(small evaluator → big reasoner)")
ax1.legend(loc="lower right", fontsize=9)
ax1.grid(alpha=0.25)
ax1.set_ylim(70, 102)

ax2.set_xlabel("Threshold τ")
ax2.set_ylabel("Fraction of trajectories stopped (%)")
ax2.set_title("How aggressively does the K9 PRM stop\non each reasoner?")
ax2.legend(loc="lower left", fontsize=9)
ax2.grid(alpha=0.25)
ax2.set_ylim(0, 105)

fig.suptitle(
    "K9 hidden-state PRM (trained on R1-1.5B) generalises to bigger reasoners",
    fontsize=12, fontweight="bold",
)
fig.tight_layout()
fig.savefig(OUT)
plt.close(fig)
print(f"✅ {OUT.name}")
