"""K15 figure — LR controller vs hidden-state PRM controller cost-Pareto."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT = ROOT / "paper/figs/fig_lr_vs_hidden_state_controller.pdf"

lr = pd.read_csv(EXP / "matched_difficulty_pareto.csv")
hs = pd.read_csv(EXP / "matched_difficulty_pareto_hidden_state.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)

# Left panel: optimistic accuracy vs tokens used
ax1.plot(lr["frac_tokens_used_vs_full"] * 100, lr["acc_optimistic_reconstruct"] * 100,
         "o-", label="LR controller", color="#5D6D7E", lw=2, markersize=7)
ax1.plot(hs["frac_tokens_used_vs_full"] * 100, hs["acc_optimistic_reconstruct"] * 100,
         "s-", label="Hidden-state PRM controller", color="#27AE60", lw=2, markersize=7)
# annotate τ values
for _, r in hs.iterrows():
    if r["tau"] in (0.7, 0.8, 0.85, 0.9, 0.95):
        ax1.annotate(f"τ={r['tau']:.2f}",
                     (r["frac_tokens_used_vs_full"] * 100,
                      r["acc_optimistic_reconstruct"] * 100),
                     xytext=(5, 5), textcoords="offset points", fontsize=7,
                     color="#27AE60")
ax1.set_xlabel("Mean tokens used (% of full trajectory)")
ax1.set_ylabel("Accuracy (full set, optimistic)")
ax1.set_title("Optimistic Pareto: hidden-state PRM enables\nhigher τ without losing trajectories")
ax1.set_ylim(60, 90)
ax1.legend(loc="lower right")
ax1.grid(alpha=0.25)

# Right panel: realistic-46% accuracy vs tokens used (the deployment-relevant view)
ax2.plot(lr["frac_tokens_used_vs_full"] * 100,
         lr["acc_realistic_reconstruct_@46pct"] * 100,
         "o-", label="LR controller", color="#5D6D7E", lw=2, markersize=7)
ax2.plot(hs["frac_tokens_used_vs_full"] * 100,
         hs["acc_realistic_reconstruct_@46pct"] * 100,
         "s-", label="Hidden-state PRM controller", color="#27AE60", lw=2, markersize=7)
for _, r in hs.iterrows():
    if r["tau"] in (0.7, 0.8, 0.85, 0.9, 0.95):
        ax2.annotate(f"τ={r['tau']:.2f}",
                     (r["frac_tokens_used_vs_full"] * 100,
                      r["acc_realistic_reconstruct_@46pct"] * 100),
                     xytext=(5, 5), textcoords="offset points", fontsize=7,
                     color="#27AE60")
ax2.set_xlabel("Mean tokens used (% of full trajectory)")
ax2.set_ylabel("Accuracy (full set, realistic 46% recovery)")
ax2.set_title("Realistic deployment: hidden-state PRM\nis dramatically better at higher τ")
ax2.set_ylim(0, 80)
ax2.legend(loc="upper left")
ax2.grid(alpha=0.25)

fig.suptitle("Hidden-state PRM controller dominates LR controller across full Pareto",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT)
plt.close(fig)
print(f"✅ {OUT.name}")
