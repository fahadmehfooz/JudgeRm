"""Compare a frontier-class open judge (Llama-3.3-70B via Groq) against our
3-judge open ensemble on the same step set. Produces the paper's
"open ensemble matches frontier-class open judge" headline correlation.

Usage:
    python scripts/compare_groq_vs_ensemble.py \\
        --groq data/raw/gsm8k_groq_llama70b_judgments.parquet \\
        --qwen data/raw/gsm8k_r1_judgments.parquet \\
        --llama data/raw/gsm8k_llama_judgments.parquet \\
        --mistral data/raw/gsm8k_mistral_judgments.parquet \\
        --out experiments/groq_vs_ensemble.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groq", required=True, type=Path)
    p.add_argument("--qwen", required=True, type=Path)
    p.add_argument("--llama", default=None, type=Path)
    p.add_argument("--mistral", default=None, type=Path)
    p.add_argument("--out", default="experiments/groq_vs_ensemble.csv", type=Path)
    p.add_argument("--summary-json", default="experiments/groq_vs_ensemble_summary.json", type=Path)
    return p.parse_args()


def _normalize_to_score(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Pick the right score column. Single-judge parquets have rating∈[1,5];
    we map to score∈[0,1]. Ensemble parquets already have mean_score."""
    df = df.copy()
    if "score" in df.columns and df["score"].notna().any():
        col = "score"
    elif "rating" in df.columns and df["rating"].notna().any():
        df["__score__"] = (df["rating"].astype(float) - 1) / 4.0
        col = "__score__"
    elif "mean_score" in df.columns:
        col = "mean_score"
    else:
        raise KeyError(f"{name}: no score/rating/mean_score column")
    return df[["problem_id", "trajectory_id", "step_id", col]].rename(
        columns={col: f"{name}_score"}
    )


def main() -> int:
    args = parse_args()

    groq = _normalize_to_score(pd.read_parquet(args.groq), "groq")
    qwen = _normalize_to_score(pd.read_parquet(args.qwen), "qwen")
    print(f"Groq:  {len(groq)} judgments")
    print(f"Qwen:  {len(qwen)} judgments")
    merged = groq.merge(qwen, on=["problem_id", "trajectory_id", "step_id"], how="inner")
    judge_cols = ["qwen_score"]

    if args.llama and args.llama.exists():
        llama = _normalize_to_score(pd.read_parquet(args.llama), "llama")
        print(f"Llama: {len(llama)} judgments")
        merged = merged.merge(llama, on=["problem_id", "trajectory_id", "step_id"], how="inner")
        judge_cols.append("llama_score")
    if args.mistral and args.mistral.exists():
        mistral = _normalize_to_score(pd.read_parquet(args.mistral), "mistral")
        print(f"Mistral: {len(mistral)} judgments")
        merged = merged.merge(mistral, on=["problem_id", "trajectory_id", "step_id"], how="inner")
        judge_cols.append("mistral_score")

    print(f"Joined: {len(merged)} steps appear in ALL judges")

    # Drop rows where any judge is null (parsing failure).
    needed = ["groq_score"] + judge_cols
    merged = merged.dropna(subset=needed)
    print(f"After drop-na: {len(merged)} steps")

    # Ensemble = unweighted mean of available open judges.
    merged["ensemble_score"] = merged[judge_cols].mean(axis=1)
    merged["abs_diff"] = (merged["ensemble_score"] - merged["groq_score"]).abs()

    # Pearson + Spearman per single judge vs Groq, and ensemble vs Groq.
    from scipy.stats import pearsonr, spearmanr  # type: ignore

    rows: list[dict] = []
    for col in judge_cols + ["ensemble_score"]:
        p, _ = pearsonr(merged["groq_score"], merged[col])
        s, _ = spearmanr(merged["groq_score"], merged[col])
        rows.append({
            "judge": col.replace("_score", ""),
            "pearson_r_vs_groq": round(float(p), 4),
            "spearman_rho_vs_groq": round(float(s), 4),
            "mean_abs_diff_vs_groq": round(float((merged["groq_score"] - merged[col]).abs().mean()), 4),
            "n": len(merged),
        })
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print()
    print("=== Correlation with Groq Llama-3.3-70B judge ===")
    print(out.to_string(index=False))

    summary = {
        "n_steps_compared": int(len(merged)),
        "judges_in_ensemble": judge_cols,
        "ensemble_pearson_r_vs_groq": float(rows[-1]["pearson_r_vs_groq"]),
        "ensemble_spearman_rho_vs_groq": float(rows[-1]["spearman_rho_vs_groq"]),
        "ensemble_mean_abs_diff_vs_groq": float(rows[-1]["mean_abs_diff_vs_groq"]),
        "best_single_judge": str(out.iloc[out["pearson_r_vs_groq"].idxmax()]["judge"]),
        "best_single_pearson_r": float(out["pearson_r_vs_groq"].max()),
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2))
    print(f"\n✅ Saved table → {args.out}")
    print(f"   Saved summary → {args.summary_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
