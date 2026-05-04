"""K3 figures — matched-difficulty / oracle-gap / cost-Pareto plots.

Reads:
    experiments/matched_difficulty_pareto.csv
    experiments/oracle_gap.csv
    experiments/matched_difficulty_strata.csv
    experiments/threshold_sweep_d1.csv

Writes:
    paper/figs/fig_cost_pareto_full_set.pdf
    paper/figs/fig_oracle_gap.pdf
    paper/figs/fig_difficulty_strata.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT = ROOT / "paper/figs"
OUT.mkdir(parents=True, exist_ok=True)

# Fixed-budget baseline numbers (from existing s1-style runs)
FIXED_BUDGET = [(512, 0.707), (1024, 0.770), (2048, 0.803), (4096, 0.830)]
FULL_MEAN_CHARS = 2020.0  # from gsm8k_r1_10k.parquet


def fig_cost_pareto():
    """Controller cost-Pareto vs fixed-budget baseline, on the FULL set."""
    csv = EXP / "matched_difficulty_pareto.csv"
    if not csv.exists():
        print(f"  [skip] {csv.name} missing")
        return
    df = pd.read_csv(csv)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))

    # Controller curves (three framings)
    ax.plot(
        df["frac_tokens_used_vs_full"] * 100,
        df["acc_optimistic_reconstruct"] * 100,
        "o-", label="Controller (optimistic reconstruction)", color="#2E86C1",
    )
    ax.plot(
        df["frac_tokens_used_vs_full"] * 100,
        df["acc_realistic_reconstruct_@46pct"] * 100,
        "s--", label="Controller (realistic, 46% recovery)", color="#E67E22",
    )
    ax.plot(
        df["frac_tokens_used_vs_full"] * 100,
        df["acc_naive_no_reconstruct"] * 100,
        "^:", label="Controller (naïve, no reconstruction)", color="#A93226",
    )

    # Fixed-budget baseline: convert tokens to % of full
    # mean chars per token ≈ 4 (GPT-style), full avg = 2020 chars ≈ 500 tokens
    # Use FULL_MEAN_CHARS and assume 1 token ≈ 4 chars for cross-plot alignment
    # (the CSV was char-based; s1 baseline was token-based)
    full_tokens = FULL_MEAN_CHARS / 4.0
    bx = [100 * min(b / full_tokens, 1.0) for b, _ in FIXED_BUDGET]
    by = [100 * a for _, a in FIXED_BUDGET]
    ax.plot(bx, by, "D-", label="s1 budget-forcing baseline", color="#5D6D7E")

    # Unconditional reference line
    full_acc = df["acc_optimistic_reconstruct"].iloc[-1] * 100
    ax.axhline(full_acc, linestyle=":", color="#7F8C8D", alpha=0.5,
               label=f"Full-length reference ({full_acc:.1f}%)")

    ax.set_xlabel("Mean tokens used (% of full trajectory)")
    ax.set_ylabel("Accuracy on FULL set (%)")
    ax.set_title("Cost-Pareto on full GSM8K 4,597 (honest controller comparison)")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.85)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 100)

    out_path = OUT / "fig_cost_pareto_full_set.pdf"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  ✅ {out_path.name}")


def fig_oracle_gap():
    """At each τ, controller-stopped-acc vs oracle top-N-by-confidence."""
    csv = EXP / "oracle_gap.csv"
    if not csv.exists():
        print(f"  [skip] {csv.name} missing")
        return
    df = pd.read_csv(csv).dropna(subset=["controller_stopped_acc"])

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(df["tau"], df["controller_stopped_acc"] * 100,
            "o-", label="Controller (stopped subset)", color="#2E86C1")
    ax.plot(df["tau"], df["oracle_topn_by_conf_acc"] * 100,
            "s-", label="Oracle top-N by confidence", color="#27AE60")
    ax.plot(df["tau"], df["random_selection_acc_exp"] * 100,
            "d--", label="Random selection (full-set mean)", color="#7F8C8D")

    # Annotate n_stopped
    for _, r in df.iterrows():
        if r["n_stopped"] > 0 and r["n_stopped"] < 4500:
            ax.annotate(f"n={int(r['n_stopped'])}",
                        (r["tau"], r["controller_stopped_acc"] * 100),
                        xytext=(5, 5), textcoords="offset points", fontsize=7)

    ax.set_xlabel("Threshold τ")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Controller is near-optimal at confidence-based selection")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25)

    out_path = OUT / "fig_oracle_gap.pdf"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  ✅ {out_path.name}")


def fig_difficulty_strata():
    """Stop-rate and accuracy lift at τ=0.85 bucketed by problem length."""
    csv = EXP / "matched_difficulty_strata.csv"
    if not csv.exists():
        print(f"  [skip] {csv.name} missing")
        return
    df = pd.read_csv(csv)
    df = df.set_index("bucket").loc[["short", "medium", "long"]].reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True)

    x = np.arange(len(df))
    w = 0.35

    # Left: stop rate vs tokens saved
    ax1.bar(x - w/2, df["frac_stopped_@0.85"] * 100, w, label="Frac stopped", color="#2E86C1")
    ax1.bar(x + w/2, df["mean_tokens_saved_overall"] * 100, w, label="Tokens saved", color="#A569BD")
    ax1.set_xticks(x); ax1.set_xticklabels(df["bucket"])
    ax1.set_ylabel("Percent")
    ax1.set_title("Controller stops more on easy problems (at τ=0.85)")
    ax1.legend()
    ax1.grid(alpha=0.25, axis="y")

    # Right: accuracy lift within bucket
    lift = (df["acc_on_stopped"] - df["acc_full"]) * 100
    ax2.bar(x, df["acc_full"] * 100, w*2, label="Full-run accuracy", color="#5D6D7E", alpha=0.8)
    ax2.bar(x, (df["acc_on_stopped"] - df["acc_full"]) * 100,
            w*2, bottom=df["acc_full"] * 100,
            label="Lift on stopped subset", color="#27AE60", alpha=0.9)
    for i, r in df.iterrows():
        lift_pp = (r["acc_on_stopped"] - r["acc_full"]) * 100
        ax2.text(i, r["acc_full"] * 100 + lift_pp / 2,
                 f"+{lift_pp:.1f}pp", ha="center", va="center",
                 fontsize=8, color="white", fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(df["bucket"])
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Lift is LARGER on harder problems (honest selection effect)")
    ax2.legend(loc="lower right")
    ax2.grid(alpha=0.25, axis="y")

    out_path = OUT / "fig_difficulty_strata.pdf"
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  ✅ {out_path.name}")


def main():
    fig_cost_pareto()
    fig_oracle_gap()
    fig_difficulty_strata()
    print(f"\n✅ Figures written to {OUT}")


if __name__ == "__main__":
    main()
