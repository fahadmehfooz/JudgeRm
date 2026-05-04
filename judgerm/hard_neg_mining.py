"""Hard-negative mining for the calibrator (Day-4 ablation).

Idea: the 3-judge ensemble agrees strongly on most steps but disagrees on a
minority. High-disagreement steps (judge std > ~0.5 on the 0-1 scale) are
"hard examples" — they probably carry more learning signal than unanimous
trivially-good or trivially-bad steps. We up-weight them at fit time and
ask whether AUC / ECE / Brier improve over a uniform-weighted baseline.

Usage:
    from judgerm.hard_neg_mining import (
        compute_disagreement,
        train_weighted_calibrator,
        evaluate_hard_negative_lift,
    )

    judge_df = compute_disagreement(judge_df, alpha=2.0)
    cal = train_weighted_calibrator(traj_df, judge_df, judge_df["disagreement_weight"].values)

The alpha-sweep entry point (`evaluate_hard_negative_lift`) reproduces the
ablation table for the paper: alpha=0 == uniform baseline, increasing alpha
== more aggressive up-weighting of disagreement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from judgerm.calibration import Calibrator
from judgerm.features import FEATURE_NAMES, trajectory_to_features
from judgerm.neural_prm import NeuralPRM, NeuralPRMConfig


DEFAULT_ALPHA = 2.0
PER_JUDGE_SCORE_COLS = ("qwen_score", "llama_score", "mistral_score")


# ---------------------------------------------------------------------------
# Disagreement weights
# ---------------------------------------------------------------------------


def _row_std_from_per_judge(row: pd.Series) -> float:
    vals = [row[c] for c in PER_JUDGE_SCORE_COLS if c in row.index and pd.notna(row[c])]
    if len(vals) < 2:
        return 0.0
    return float(np.std(vals, ddof=0))


def compute_disagreement(
    judge_df: pd.DataFrame,
    alpha: float = DEFAULT_ALPHA,
    std_col: str = "std_score",
) -> pd.DataFrame:
    """Add a `disagreement_weight` column to the ensemble judgments df.

    weight = 1 + alpha * std_score

    Falls back to recomputing std from the per-judge score columns
    (`qwen_score`, `llama_score`, `mistral_score`) when `std_score` is missing
    or NaN — useful when a long-format judgments parquet has been pivoted to
    wide without an aggregated std column.
    """
    out = judge_df.copy()
    if std_col not in out.columns:
        out[std_col] = np.nan
    std = out[std_col].astype(float)
    if std.isna().any():
        per_judge_present = [c for c in PER_JUDGE_SCORE_COLS if c in out.columns]
        if per_judge_present:
            recomputed = out.apply(_row_std_from_per_judge, axis=1)
            std = std.where(~std.isna(), recomputed)
    std = std.fillna(0.0).clip(lower=0.0)
    out[std_col] = std
    out["disagreement_weight"] = (1.0 + float(alpha) * std).astype(float)
    return out


# ---------------------------------------------------------------------------
# Joining ensemble judgments to trajectory steps
# ---------------------------------------------------------------------------


def _build_calibrator_dataset(
    traj_df: pd.DataFrame,
    judge_df: pd.DataFrame,
    score_col: str = "mean_score",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Project trajectories + ensemble judgments into (X, y, weights, audit).

    Mirrors `scripts/train_prm.py::_build_dataset` but additionally pulls the
    `disagreement_weight` column produced by `compute_disagreement`.
    """
    traj_df = traj_df.copy()
    traj_df["correct"] = (
        traj_df["final_answer"].astype(str).str.strip()
        == traj_df["gold_answer"].astype(str).str.strip()
    )

    jd = judge_df.copy()
    if score_col not in jd.columns:
        if "rating" in jd.columns:
            jd[score_col] = (jd["rating"].astype(float) - 1.0) / 4.0
        else:
            raise KeyError(
                f"judge_df missing '{score_col}' and 'rating' fallback; got cols={list(jd.columns)}"
            )
    if "disagreement_weight" not in jd.columns:
        jd["disagreement_weight"] = 1.0

    jd_idx = jd.set_index(["problem_id", "trajectory_id", "step_id"])

    rows_X: list[np.ndarray] = []
    rows_y: list[int] = []
    rows_w: list[float] = []
    audit: list[dict] = []

    for _, t in traj_df.iterrows():
        steps = list(t["steps"])
        pid, tid = t["problem_id"], int(t["trajectory_id"])
        ratings: list[float] = []
        weights: list[float] = []
        for step_id in range(len(steps)):
            try:
                row = jd_idx.loc[(pid, tid, step_id)]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                score = float(row[score_col])
                if not np.isfinite(score):
                    score = 0.5
                w = float(row["disagreement_weight"])
                if not np.isfinite(w) or w <= 0:
                    w = 1.0
            except (KeyError, ValueError, TypeError):
                score = 0.5
                w = 1.0
            ratings.append(score * 4.0 + 1.0)
            weights.append(w)
        feats = trajectory_to_features(steps, ratings)
        label = int(t["correct"])
        for step_id, fv in enumerate(feats):
            rows_X.append(fv)
            rows_y.append(label)
            rows_w.append(weights[step_id])
            audit.append({
                "problem_id": pid,
                "trajectory_id": tid,
                "step_id": step_id,
                "correct": label,
            })

    X = np.stack(rows_X) if rows_X else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    y = np.array(rows_y, dtype=np.int32)
    w = np.array(rows_w, dtype=np.float32)
    return X, y, w, pd.DataFrame(audit)


# ---------------------------------------------------------------------------
# Weighted trainers
# ---------------------------------------------------------------------------


def train_weighted_calibrator(
    traj_df: pd.DataFrame,
    judge_df: pd.DataFrame,
    weights: Optional[np.ndarray] = None,
    score_col: str = "mean_score",
    feature_names: Optional[list[str]] = None,
) -> Calibrator:
    """Fit a Calibrator with optional per-step `sample_weight`.

    If `weights` is None, the calibrator falls back to the uniform-weighted
    baseline (matches `scripts/train_prm.py`). If `weights` is provided it
    must be aligned with the step-level rows produced by `_build_calibrator_dataset`
    OR with the rows of `judge_df` keyed by (problem_id, trajectory_id, step_id) —
    in the latter case set them via `compute_disagreement` first and they'll
    flow through automatically.
    """
    X, y, dataset_w, _ = _build_calibrator_dataset(traj_df, judge_df, score_col=score_col)
    if weights is None:
        sw = dataset_w
    else:
        weights = np.asarray(weights, dtype=np.float32)
        if len(weights) == len(y):
            sw = weights
        else:
            # Caller passed judge-df-aligned weights; trust the dataset's
            # already-joined per-step weights from compute_disagreement.
            sw = dataset_w
    if np.allclose(sw, 1.0):
        sw = None  # let LR/IsoReg use their own defaults
    return Calibrator().fit(X, y, feature_names=feature_names or list(FEATURE_NAMES),
                            sample_weight=sw)


def train_weighted_neural_prm(
    df: pd.DataFrame,
    weights: Optional[np.ndarray] = None,
    val_df: Optional[pd.DataFrame] = None,
    config: Optional[NeuralPRMConfig] = None,
    embedder=None,
    sample_weight_col: str = "sample_weight",
    verbose: bool = False,
) -> NeuralPRM:
    """Fit a NeuralPRM with optional per-step weights.

    `df` is the step-level frame produced by `judgerm.neural_prm.build_training_frame`
    (columns: step_text, hand_features, judge_score, label). `weights`, if
    provided, becomes the `sample_weight_col` column in the dataframe (and
    must align row-for-row with `df`).
    """
    df = df.copy()
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float32)
        if len(weights) != len(df):
            raise ValueError(
                f"weights length {len(weights)} != df length {len(df)}"
            )
        df[sample_weight_col] = weights
    elif sample_weight_col not in df.columns:
        df[sample_weight_col] = 1.0
    prm = NeuralPRM(config=config, embedder=embedder)
    return prm.fit(df, val_df=val_df, verbose=verbose, sample_weight_col=sample_weight_col)


# ---------------------------------------------------------------------------
# Alpha sweep
# ---------------------------------------------------------------------------


@dataclass
class AlphaSweepRow:
    alpha: float
    n_train: int
    n_val: int
    mean_weight: float
    auc: float
    ece: float
    brier: float


def evaluate_hard_negative_lift(
    traj_df: pd.DataFrame,
    judge_df: pd.DataFrame,
    eval_traj_df: pd.DataFrame,
    eval_judge_df: pd.DataFrame,
    alpha_sweep: Optional[list[float]] = None,
    score_col: str = "mean_score",
) -> pd.DataFrame:
    """Run the hard-neg calibrator at each alpha; return one metrics row per alpha.

    alpha=0 is the uniform-weighted baseline and is reported alongside the
    weighted variants so the lift (Δ AUC, Δ ECE) is read directly off the table.
    """
    alpha_sweep = list(alpha_sweep) if alpha_sweep is not None else [0.0, 1.0, 2.0, 5.0]

    # Build val features once — they don't depend on alpha.
    eval_judge_uniform = compute_disagreement(eval_judge_df, alpha=0.0)
    X_val, y_val, _, _ = _build_calibrator_dataset(
        eval_traj_df, eval_judge_uniform, score_col=score_col
    )

    rows: list[dict] = []
    for alpha in alpha_sweep:
        weighted = compute_disagreement(judge_df, alpha=alpha)
        X_tr, y_tr, w_tr, _ = _build_calibrator_dataset(
            traj_df, weighted, score_col=score_col
        )
        sw = None if alpha == 0.0 or np.allclose(w_tr, 1.0) else w_tr
        cal = Calibrator().fit(
            X_tr, y_tr, feature_names=list(FEATURE_NAMES), sample_weight=sw
        )
        m = cal.evaluate(X_val, y_val)
        rows.append({
            "alpha": float(alpha),
            "n_train": int(len(y_tr)),
            "n_val": int(len(y_val)),
            "mean_weight": float(np.mean(w_tr)) if len(w_tr) else 1.0,
            "auc": float(m.auc),
            "ece": float(m.ece),
            "brier": float(m.brier),
        })
    return pd.DataFrame(rows)
