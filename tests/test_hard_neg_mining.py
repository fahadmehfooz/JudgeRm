"""Offline tests for judgerm/hard_neg_mining.py.

Synthetic data only — no parquet files required. The point of these tests is
to lock the contract: weights flow through Calibrator/NeuralPRM correctly, the
unweighted path stays bit-identical to the prior baseline, and alpha=0 in the
sweep matches the baseline numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from judgerm.calibration import Calibrator
from judgerm.features import FEATURE_NAMES, step_features
from judgerm.hard_neg_mining import (
    DEFAULT_ALPHA,
    compute_disagreement,
    evaluate_hard_negative_lift,
    train_weighted_calibrator,
    train_weighted_neural_prm,
)
from judgerm.neural_prm import HashEmbedder, NeuralPRMConfig


# ---------------------------------------------------------------------------
# Fixtures (helpers, not @pytest.fixture — used by multiple tests)
# ---------------------------------------------------------------------------


def _toy_judge_df(n_traj: int = 6, n_steps: int = 5, seed: int = 0) -> pd.DataFrame:
    """Wide-format ensemble judgments with mean_score + std_score columns."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for pid in range(n_traj):
        for sid in range(n_steps):
            qs = float(rng.uniform(0.2, 1.0))
            ls = float(rng.uniform(0.2, 1.0))
            ms = float(rng.uniform(0.2, 1.0))
            scores = np.array([qs, ls, ms])
            rows.append({
                "problem_id": f"p-{pid}",
                "trajectory_id": 0,
                "step_id": sid,
                "qwen_score": qs,
                "llama_score": ls,
                "mistral_score": ms,
                "mean_score": float(scores.mean()),
                "std_score": float(scores.std(ddof=0)),
            })
    return pd.DataFrame(rows)


def _toy_traj_df(n_traj: int = 6, n_steps: int = 5, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1000)
    rows: list[dict] = []
    for pid in range(n_traj):
        steps = [f"step {sid} of trajectory {pid}" for sid in range(n_steps)]
        gold = "42"
        # Half correct, half not — keeps both classes present.
        final = "42" if pid % 2 == 0 else "13"
        rows.append({
            "problem_id": f"p-{pid}",
            "trajectory_id": 0,
            "steps": steps,
            "final_answer": final,
            "gold_answer": gold,
        })
    _ = rng  # silence unused
    return pd.DataFrame(rows)


def _toy_neural_df(n: int = 24, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for i in range(n):
        js = float(rng.uniform(0, 1))
        text = f"row {i} " + " ".join(rng.choice(
            ["add", "mul", "div", "solve", "x", "y"], size=4))
        hf = step_features(text, i % 5, judge_rating=js * 4 + 1, total_steps_hint=5)
        label = float(np.clip(js + rng.normal(0, 0.05), 0.0, 1.0))
        rows.append({
            "problem_id": f"p-{i // 5}",
            "trajectory_id": 0,
            "step_id": i % 5,
            "step_text": text,
            "judge_score": js,
            "hand_features": hf,
            "label": label,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# compute_disagreement
# ---------------------------------------------------------------------------


def test_compute_disagreement_default_alpha():
    df = _toy_judge_df()
    out = compute_disagreement(df)
    expected = 1.0 + DEFAULT_ALPHA * df["std_score"].astype(float)
    assert "disagreement_weight" in out.columns
    assert np.allclose(out["disagreement_weight"].values, expected.values)


def test_compute_disagreement_custom_alpha():
    df = _toy_judge_df()
    out = compute_disagreement(df, alpha=4.0)
    expected = 1.0 + 4.0 * df["std_score"].astype(float)
    assert np.allclose(out["disagreement_weight"].values, expected.values)
    # alpha=0 must give weight==1 everywhere
    out0 = compute_disagreement(df, alpha=0.0)
    assert np.allclose(out0["disagreement_weight"].values, 1.0)


def test_compute_disagreement_recovers_std_from_per_judge():
    """If std_score is missing/NaN we fall back to per-judge cols."""
    df = _toy_judge_df()
    df["std_score"] = np.nan
    out = compute_disagreement(df, alpha=2.0)
    # Recomputed weights should be > 1 wherever judges actually disagree.
    assert (out["disagreement_weight"].values >= 1.0).all()
    # Independently recompute from the per-judge cols to compare.
    expected_std = df[["qwen_score", "llama_score", "mistral_score"]].std(axis=1, ddof=0)
    assert np.allclose(out["disagreement_weight"].values,
                       (1.0 + 2.0 * expected_std).values, atol=1e-6)


# ---------------------------------------------------------------------------
# Calibrator.fit backward-compat + sample_weight effect
# ---------------------------------------------------------------------------


def test_calibrator_fit_without_weights_still_works():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, len(FEATURE_NAMES))).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int32)
    cal = Calibrator().fit(X, y)
    probs = cal.predict_proba(X)
    assert probs.shape == (60,)
    assert ((probs >= 0) & (probs <= 1)).all()


def test_calibrator_fit_with_weights_changes_model():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, len(FEATURE_NAMES))).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.int32)

    base = Calibrator().fit(X, y)
    # Weight one half of the data 10x — coefficients should differ from uniform.
    w = np.ones(len(X), dtype=np.float32)
    w[: len(X) // 2] = 10.0
    weighted = Calibrator().fit(X, y, sample_weight=w)
    assert not np.allclose(base.lr.coef_, weighted.lr.coef_, atol=1e-4), (
        "weights had no effect on LR coefficients"
    )


# ---------------------------------------------------------------------------
# train_weighted_calibrator
# ---------------------------------------------------------------------------


def test_train_weighted_calibrator_fits():
    judge_df = compute_disagreement(_toy_judge_df(), alpha=2.0)
    traj_df = _toy_traj_df()
    cal = train_weighted_calibrator(traj_df, judge_df)
    assert cal.lr is not None and cal.iso is not None


def test_train_weighted_calibrator_alpha0_matches_uniform():
    """alpha=0 ⇒ all weights == 1 ⇒ same solution as the unweighted baseline."""
    j0 = compute_disagreement(_toy_judge_df(), alpha=0.0)
    traj = _toy_traj_df()

    weighted = train_weighted_calibrator(traj, j0)
    # Manually rebuild the unweighted dataset the same way and fit a vanilla
    # Calibrator — they must match coefficient-for-coefficient.
    from judgerm.hard_neg_mining import _build_calibrator_dataset
    X, y, _, _ = _build_calibrator_dataset(traj, j0)
    baseline = Calibrator().fit(X, y, feature_names=list(FEATURE_NAMES))

    assert np.allclose(weighted.lr.coef_, baseline.lr.coef_, atol=1e-6)
    assert np.allclose(weighted.lr.intercept_, baseline.lr.intercept_, atol=1e-6)


# ---------------------------------------------------------------------------
# train_weighted_neural_prm
# ---------------------------------------------------------------------------


def test_train_weighted_neural_prm_runs_with_uniform_weights():
    df = _toy_neural_df()
    cfg = NeuralPRMConfig(max_epochs=3, patience=2, batch_size=8, hidden_sizes=(8,))
    prm = train_weighted_neural_prm(
        df, weights=None, config=cfg, embedder=HashEmbedder(dim=16)
    )
    probs = prm.predict_proba(df)
    assert probs.shape == (len(df),)


def test_train_weighted_neural_prm_runs_with_disagreement_weights():
    df = _toy_neural_df()
    rng = np.random.default_rng(7)
    w = (1.0 + 2.0 * rng.uniform(0, 0.5, size=len(df))).astype(np.float32)
    cfg = NeuralPRMConfig(max_epochs=3, patience=2, batch_size=8, hidden_sizes=(8,))
    prm = train_weighted_neural_prm(
        df, weights=w, config=cfg, embedder=HashEmbedder(dim=16)
    )
    assert prm.head is not None


# ---------------------------------------------------------------------------
# evaluate_hard_negative_lift
# ---------------------------------------------------------------------------


def test_alpha_sweep_returns_one_row_per_alpha():
    judge_df = _toy_judge_df()
    traj_df = _toy_traj_df()
    out = evaluate_hard_negative_lift(
        traj_df, judge_df, traj_df, judge_df, alpha_sweep=[0.0, 1.0, 2.0]
    )
    assert list(out["alpha"].values) == [0.0, 1.0, 2.0]
    for col in ("auc", "ece", "brier", "n_train", "n_val", "mean_weight"):
        assert col in out.columns
    # alpha=0 ⇒ mean_weight == 1.0
    row0 = out[out["alpha"] == 0.0].iloc[0]
    assert abs(float(row0["mean_weight"]) - 1.0) < 1e-6
    # alpha>0 ⇒ mean_weight > 1.0 (unless all judges perfectly agreed, which
    # they don't on the synthetic frame).
    row2 = out[out["alpha"] == 2.0].iloc[0]
    assert float(row2["mean_weight"]) > 1.0


def test_alpha0_baseline_metrics_match_unweighted_calibrator():
    """alpha=0 row in the sweep should match a freshly trained unweighted
    calibrator's metrics on the same eval frame."""
    judge_df = _toy_judge_df()
    traj_df = _toy_traj_df()
    out = evaluate_hard_negative_lift(
        traj_df, judge_df, traj_df, judge_df, alpha_sweep=[0.0]
    )

    from judgerm.hard_neg_mining import _build_calibrator_dataset
    j0 = compute_disagreement(judge_df, alpha=0.0)
    X, y, _, _ = _build_calibrator_dataset(traj_df, j0)
    baseline = Calibrator().fit(X, y, feature_names=list(FEATURE_NAMES))
    m = baseline.evaluate(X, y)

    row = out.iloc[0]
    assert abs(float(row["auc"]) - m.auc) < 1e-9
    assert abs(float(row["ece"]) - m.ece) < 1e-9
    assert abs(float(row["brier"]) - m.brier) < 1e-9
