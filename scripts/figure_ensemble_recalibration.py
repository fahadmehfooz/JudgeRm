"""Figure: ensemble PRM controller after recalibration (R17b).

Compares 3 PRM controller variants:
  - K9 MC PRM (R15)
  - K17 ensemble PRM, isotonic recal (failed)
  - K17 ensemble PRM, two-stage recal (works)

Outputs:
    paper/figs/fig_ensemble_recalibration.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "experiments/threshold_sweep_ensemble_v2.csv"   # isotonic + two-stage
MC = ROOT / "experiments/threshold_sweep_hidden_state.csv"   # K9 MC controller (R15)
OUT = ROOT / "paper/figs/fig_ensemble_recalibration.pdf"


def main() -> int:
    v2 = pd.read_csv(V2)
    mc = pd.read_csv(MC)
    # mc has different schema; map columns
    mc_clean = mc[["threshold", "n_early_stopped", "mean_tokens_saved_overall",
                   "full_accuracy_on_stopped", "acc_realistic_reconstruct_@46pct"]].copy()
    mc_clean = mc_clean.rename(columns={
        "threshold": "tau", "n_early_stopped": "n_stopped",
        "mean_tokens_saved_overall": "tokens_saved_overall",
        "full_accuracy_on_stopped": "acc_on_stopped",
        "acc_realistic_reconstruct_@46pct": "acc_realistic_46pct",
    })
    mc_clean["frac_stopped"] = mc_clean["n_stopped"] / 4597
    mc_clean["label"] = "k9_mc"

    iso = v2[v2["label"] == "isotonic"][["tau", "n_stopped", "frac_stopped",
        "tokens_saved_overall", "acc_on_stopped", "acc_realistic_46pct"]].copy()
    iso["label"] = "isotonic"
    ts = v2[v2["label"] == "twostage"][["tau", "n_stopped", "frac_stopped",
        "tokens_saved_overall", "acc_on_stopped", "acc_realistic_46pct"]].copy()
    ts["label"] = "twostage"
    df = pd.concat([mc_clean, iso, ts], ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"k9_mc": "#3a78b5", "isotonic": "#888", "twostage": "#c0392b"}
    for label in ["k9_mc", "isotonic", "twostage"]:
        sub = df[df["label"] == label].sort_values("tau")
        axes[0].plot(sub["tokens_saved_overall"], sub["acc_realistic_46pct"],
                     marker="o", label=label, color=colors[label], linewidth=2)
        axes[1].plot(sub["frac_stopped"], sub["acc_on_stopped"],
                     marker="o", label=label, color=colors[label], linewidth=2)

    axes[0].set_xlabel("Tokens saved overall")
    axes[0].set_ylabel("Realistic accuracy (46% recovery)")
    axes[0].set_title("Realistic-deployment cost-Pareto", fontsize=10)
    axes[0].grid(alpha=0.3); axes[0].legend()

    axes[1].set_xlabel("Fraction of trajectories stopped")
    axes[1].set_ylabel("Accuracy on stopped subset")
    axes[1].set_title("Selector quality at each aggression", fontsize=10)
    axes[1].grid(alpha=0.3); axes[1].legend()

    plt.tight_layout()
    OUT.parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(OUT)
    print(f"✅ wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
