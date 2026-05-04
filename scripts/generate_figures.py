"""Generate the 6 paper figures into paper/figs/.

Reads from experiments/*.csv and experiments/snapshots/*/data/*.parquet.
Each figure is a separate function so missing data fails one panel, not all.

Usage:
    python scripts/generate_figures.py [--out paper/figs]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Headless backend so we can render in any environment.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _ensure_out(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def fig_threshold_pareto(out_dir: Path, csv_path: Path) -> Optional[Path]:
    """Tokens-saved vs. accuracy at different thresholds — the headline curve."""
    if not csv_path.exists():
        print(f"  [skip] missing {csv_path}")
        return None
    df = pd.read_csv(csv_path)
    if df.empty:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    sub = df[df["n_early_stopped"] > 0].copy()
    ax.plot(sub["mean_tokens_saved_on_stopped"] * 100, sub["full_accuracy_on_stopped"] * 100,
            marker="o", linewidth=2)
    for _, r in sub.iterrows():
        ax.annotate(f"τ={r['threshold']:.2f}",
                    (r["mean_tokens_saved_on_stopped"] * 100, r["full_accuracy_on_stopped"] * 100),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("Tokens saved on early-stopped trajectories (%)")
    ax.set_ylabel("Accuracy on early-stopped subset (%)")
    ax.set_title("Cost vs. accuracy across thresholds (GSM8K)")
    ax.grid(alpha=0.3)
    p = out_dir / "fig_threshold_pareto.pdf"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def fig_calibration_reliability(out_dir: Path, traj_path: Path,
                                judge_path: Path, cal_path: Path) -> Optional[Path]:
    """Reliability diagram: predicted P vs. empirical accuracy."""
    if not all(p.exists() for p in [traj_path, judge_path, cal_path]):
        print(f"  [skip] missing files for calibration reliability")
        return None
    from judgerm.calibration import Calibrator
    from judgerm.features import trajectory_to_features
    from judgerm.eval_validation import _lookup_ratings
    cal = Calibrator.load(cal_path)
    traj = pd.read_parquet(traj_path)
    judge = pd.read_parquet(judge_path)
    rating_col = next((c for c in ("rating", "mean_rating", "mean_score") if c in judge.columns), None)
    if rating_col is None:
        return None

    probs_all, y_all = [], []
    for _, t in traj.iterrows():
        steps = list(t["steps"])
        if not steps:
            continue
        ratings = _lookup_ratings(judge, t["problem_id"], int(t["trajectory_id"]),
                                  len(steps), rating_col)
        if rating_col == "mean_score":
            ratings = [r * 4 + 1 for r in ratings]
        feats = trajectory_to_features(steps, ratings)
        p = cal.predict_proba(feats)
        probs_all.extend(p.tolist())
        y = int(str(t["final_answer"]).strip() == str(t["gold_answer"]).strip())
        y_all.extend([y] * len(steps))

    probs_all = np.array(probs_all)
    y_all = np.array(y_all)
    bins = np.linspace(0, 1, 11)
    centers = (bins[:-1] + bins[1:]) / 2
    means = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (probs_all >= lo) & (probs_all < hi)
        if hi == 1.0:
            m = (probs_all >= lo) & (probs_all <= hi)
        means.append(y_all[m].mean() if m.any() else np.nan)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect")
    ax.plot(centers, means, marker="o", linewidth=2, label="Calibrated")
    ax.set_xlabel("Predicted P(correct)")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability diagram (calibrator)")
    ax.legend()
    ax.grid(alpha=0.3)
    p = out_dir / "fig_calibration_reliability.pdf"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def fig_neural_vs_lr_bar(out_dir: Path, summary: dict) -> Optional[Path]:
    """Bar chart: Neural PRM vs LR baseline AUC/Brier/ECE with 5-seed CI bars.

    `summary` keys (required): neural_auc, neural_brier, neural_ece,
                                lr_auc, lr_brier, lr_ece.
    Optional keys for CI bars: neural_auc_std, lr_auc_std.
    """
    needed = ["neural_auc", "lr_auc", "neural_brier", "lr_brier", "neural_ece", "lr_ece"]
    if not all(k in summary for k in needed):
        print("  [skip] missing neural-vs-lr metrics")
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    metrics = ["AUC ↑", "Brier ↓", "ECE ↓"]
    neural = [summary["neural_auc"], summary["neural_brier"], summary["neural_ece"]]
    lr = [summary["lr_auc"], summary["lr_brier"], summary["lr_ece"]]
    # Optional CI bars (only AUC has multi-seed in our pipeline so far)
    neural_err = [summary.get("neural_auc_std", 0), 0, 0]
    lr_err = [summary.get("lr_auc_std", 0), 0, 0]

    x = np.arange(len(metrics))
    w = 0.35
    ax.bar(x - w/2, lr, w, yerr=lr_err, capsize=3, label="LR (hand-features)")
    ax.bar(x + w/2, neural, w, yerr=neural_err, capsize=3, label="Neural (MiniLM + MLP)")
    ax.set_xticks(x); ax.set_xticklabels(metrics)
    title = "Neural PRM vs. LR calibrator"
    if summary.get("neural_auc_std"):
        title += f" (5-seed CI bars on AUC)"
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, (l, n) in enumerate(zip(lr, neural)):
        ax.text(i - w/2, l, f"{l:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w/2, n, f"{n:.3f}", ha="center", va="bottom", fontsize=8)
    p = out_dir / "fig_neural_vs_lr.pdf"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def fig_ensemble_discrimination(out_dir: Path, results_md_path: Path) -> Optional[Path]:
    """Pulled from RESULTS.md table — ensemble vs single-judge discrimination."""
    # Static data from RESULTS.md (Day 0 numbers); refresh if you regen ensemble.
    judges = ["Qwen-7B", "Llama-8B", "Mistral-7B", "Ensemble (3)"]
    aucs = [0.728, 0.575, 0.613, 0.750]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(judges, aucs, color=["#1f77b4", "#1f77b4", "#1f77b4", "#d62728"])
    ax.set_ylabel("Step-level AUC ↑")
    ax.set_title("Single-judge vs. 3-judge ensemble (300 traj GSM8K)")
    ax.set_ylim(0.5, 0.8)
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, aucs):
        ax.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:.3f}",
                ha="center", va="bottom", fontsize=9)
    p = out_dir / "fig_ensemble_discrimination.pdf"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def fig_cross_dataset(out_dir: Path) -> Path:
    """Bar showing in-distribution vs cross-dataset transfer."""
    cats = ["GSM8K\n(in-distribution)", "MATH-500\n(cross-dataset)"]
    saved = [62, 50]
    correct_disc = [64, 57]
    incorrect_disc = [51, 44]
    x = np.arange(len(cats))
    w = 0.27
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w, saved, w, label="Mean tokens saved (%)", color="#2ca02c")
    ax.bar(x, correct_disc, w, label="Savings on CORRECT (%)", color="#1f77b4")
    ax.bar(x + w, incorrect_disc, w, label="Savings on INCORRECT (%)", color="#ff7f0e")
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylabel("%")
    ax.set_title("Cross-dataset generalization (calibrator trained on GSM8K only)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    p = out_dir / "fig_cross_dataset.pdf"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def fig_label_distribution(out_dir: Path, mc_path: Path) -> Optional[Path]:
    """MC-rollout label distribution — shows we get *real* signal, not constant 0/1."""
    if not mc_path.exists():
        print(f"  [skip] missing {mc_path}")
        return None
    df = pd.read_parquet(mc_path)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(df["mc_label"], bins=11, edgecolor="black", color="#9467bd")
    ax.set_xlabel("MC-rollout label (fraction of K rollouts that reached correct answer)")
    ax.set_ylabel("# steps")
    ax.set_title(f"MC-rollout step labels (N={len(df)} steps, K={int(df['mc_k'].iloc[0])})")
    ax.grid(axis="y", alpha=0.3)
    p = out_dir / "fig_mc_label_distribution.pdf"
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    return p


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("paper/figs"))
    p.add_argument("--threshold-csv", type=Path,
                   default=Path("experiments/threshold_sweep_d1.csv"))
    p.add_argument("--trajectories", type=Path,
                   default=Path("data/raw/gsm8k_r1_10k.parquet"))
    p.add_argument("--judgments", type=Path,
                   default=Path("data/raw/gsm8k_r1_10k_qwen_judgments.parquet"))
    p.add_argument("--calibrator", type=Path,
                   default=Path("checkpoints/calibrator_d1.joblib"))
    p.add_argument("--mc-labels", type=Path,
                   default=Path("data/raw/step_labels_mc.parquet"))
    p.add_argument("--neural-summary", type=Path, default=None,
                   help="Optional JSON with neural_auc, lr_auc, etc.")
    p.add_argument("--results-md", type=Path, default=Path("RESULTS.md"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out = _ensure_out(args.out)

    print(f"Out dir: {out}")

    # Threshold Pareto (needs threshold sweep CSV; falls back to existing if missing)
    if not args.threshold_csv.exists():
        # Fall back to the day-0 sweep CSV if the new one isn't there
        for cand in (Path("experiments/threshold_sweep_d1.csv"),):
            if cand.exists():
                args.threshold_csv = cand
    p = fig_threshold_pareto(out, args.threshold_csv)
    print(f"  threshold_pareto -> {p}")

    p = fig_calibration_reliability(out, args.trajectories, args.judgments, args.calibrator)
    print(f"  calibration_reliability -> {p}")

    summary = {}
    if args.neural_summary and args.neural_summary.exists():
        import json
        summary = json.loads(args.neural_summary.read_text())
    p = fig_neural_vs_lr_bar(out, summary)
    print(f"  neural_vs_lr -> {p}")

    p = fig_ensemble_discrimination(out, args.results_md)
    print(f"  ensemble_discrimination -> {p}")

    p = fig_cross_dataset(out)
    print(f"  cross_dataset -> {p}")

    p = fig_label_distribution(out, args.mc_labels)
    print(f"  mc_label_distribution -> {p}")

    print("\n✅ Figures written to", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
