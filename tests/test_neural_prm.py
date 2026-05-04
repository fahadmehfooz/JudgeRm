"""Offline tests for judgerm/neural_prm.py.

Uses the HashEmbedder (no 22M-param download) so the test run is ~1 second
and doesn't hit the network. SentenceTransformerBackbone is exercised in a
separate slow test, skipped by default.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from judgerm.features import FEATURE_NAMES, step_features
from judgerm.neural_prm import (
    HashEmbedder,
    NeuralPRM,
    NeuralPRMConfig,
    build_training_frame,
    calibrator_baseline_metrics,
)


def _toy_dataset(n_trajectories: int = 20, n_steps: int = 8, seed: int = 0) -> pd.DataFrame:
    """Synthetic soft-labeled step rows where label correlates with judge_score.

    The label generator is intentionally noisy but learnable: label = sigmoid
    of a linear combination of judge_score and step_idx. The MLP should beat
    random (AUC > 0.6) on this.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for pid in range(n_trajectories):
        for sid in range(n_steps):
            js = float(rng.uniform(0, 1))
            text = f"trajectory {pid} step {sid} score token " + " ".join(rng.choice(
                ["add", "multiply", "divide", "solve", "equation", "simplify"], size=5))
            hf = step_features(text, sid, judge_rating=js * 4 + 1, total_steps_hint=n_steps)
            # Teach the model: label correlates with judge_score.
            p = 1 / (1 + np.exp(-(4 * js - 2 + 0.1 * sid)))
            label = float(p + rng.normal(0, 0.05))
            label = float(np.clip(label, 0.0, 1.0))
            rows.append({
                "problem_id": f"p-{pid}",
                "trajectory_id": 0,
                "step_id": sid,
                "step_text": text,
                "judge_score": js,
                "hand_features": hf,
                "label": label,
            })
    return pd.DataFrame(rows)


def test_hash_embedder_shape_and_determinism():
    e = HashEmbedder(dim=32)
    out1 = e(["hello world", "hello universe"])
    out2 = e(["hello world", "hello universe"])
    assert out1.shape == (2, 32)
    assert np.allclose(out1, out2)  # deterministic (md5)
    # Different texts give different vectors
    assert not np.allclose(out1[0], out1[1])


def test_neural_prm_fits_and_beats_random():
    df = _toy_dataset(n_trajectories=40, n_steps=10, seed=1)
    cfg = NeuralPRMConfig(max_epochs=30, patience=5, batch_size=64, hidden_sizes=(32, 16))
    prm = NeuralPRM(config=cfg, embedder=HashEmbedder(dim=32))
    prm.fit(df, verbose=False)

    metrics = prm.evaluate(df)
    assert metrics.n == len(df)
    # Synthetic problem is easy; AUC should comfortably beat 0.6.
    assert metrics.auc > 0.6, f"AUC too low: {metrics.auc:.3f}"
    # Brier should be well under the "predict 0.5 everywhere" ceiling of 0.25.
    assert metrics.brier < 0.25, f"Brier too high: {metrics.brier:.3f}"


def test_save_and_load_roundtrip(tmp_path: Path):
    df = _toy_dataset(n_trajectories=20, n_steps=6, seed=2)
    cfg = NeuralPRMConfig(max_epochs=5, batch_size=32, hidden_sizes=(16,))
    prm = NeuralPRM(config=cfg, embedder=HashEmbedder(dim=32))
    prm.fit(df)

    p = tmp_path / "head.pt"
    prm.save(p)
    assert p.exists()

    restored = NeuralPRM.load(p, embedder=HashEmbedder(dim=32))
    assert restored.head is not None
    assert restored._in_dim == prm._in_dim

    # Predictions should match within fp tolerance.
    orig = prm.predict_proba(df)
    back = restored.predict_proba(df)
    assert np.allclose(orig, back, atol=1e-5)


def test_trajectory_disjoint_val_split():
    """Same trajectory's steps must not end up in both train and val."""
    df = _toy_dataset(n_trajectories=10, n_steps=5)
    prm = NeuralPRM(embedder=HashEmbedder(dim=16))
    val, train = prm._carve_val(df, frac=0.3)
    train_keys = set((r.problem_id, r.trajectory_id) for r in train.itertuples())
    val_keys = set((r.problem_id, r.trajectory_id) for r in val.itertuples())
    assert train_keys.isdisjoint(val_keys), \
        f"Leakage: overlapping traj keys {train_keys & val_keys}"


def test_build_training_frame_joins_mc_labels():
    traj = pd.DataFrame([{
        "problem_id": "p1", "trajectory_id": 0,
        "steps": ["a", "b"],
        "final_answer": "42", "gold_answer": "42",
    }])
    judge = pd.DataFrame([
        {"problem_id": "p1", "trajectory_id": 0, "step_id": 0, "mean_score": 0.9},
        {"problem_id": "p1", "trajectory_id": 0, "step_id": 1, "mean_score": 0.6},
    ])
    mc = pd.DataFrame([
        {"problem_id": "p1", "trajectory_id": 0, "step_id": 0, "mc_label": 0.75},
        {"problem_id": "p1", "trajectory_id": 0, "step_id": 1, "mc_label": 0.25},
    ])
    out = build_training_frame(traj, judge, mc)
    assert len(out) == 2
    # MC labels (not trajectory-level correctness) should be used.
    assert float(out.iloc[0]["label"]) == 0.75
    assert float(out.iloc[1]["label"]) == 0.25
    assert float(out.iloc[0]["judge_score"]) == 0.9


def test_build_training_frame_falls_back_to_trajectory_label():
    traj = pd.DataFrame([{
        "problem_id": "p1", "trajectory_id": 0,
        "steps": ["a"],
        "final_answer": "42", "gold_answer": "43",  # wrong
    }])
    judge = pd.DataFrame([
        {"problem_id": "p1", "trajectory_id": 0, "step_id": 0, "mean_score": 0.9},
    ])
    out = build_training_frame(traj, judge, mc_df=None)
    assert float(out.iloc[0]["label"]) == 0.0


def test_calibrator_baseline_runs():
    df = _toy_dataset(n_trajectories=30, n_steps=6)
    m = calibrator_baseline_metrics(df)
    assert m.n == len(df)
    assert 0.0 <= m.ece <= 1.0
    assert 0.0 <= m.auc <= 1.0


# ---------------------------------------------------------------------------
# Optional: real MiniLM backbone (slow; skip by default).
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("NEURAL_PRM_TEST_REAL_BACKBONE") != "1",
    reason="Real MiniLM backbone tests are opt-in (set NEURAL_PRM_TEST_REAL_BACKBONE=1)"
)
def test_sentence_transformer_backbone_shape():
    from judgerm.neural_prm import SentenceTransformerBackbone
    e = SentenceTransformerBackbone()
    out = e(["hello", "world goes here"])
    assert out.shape == (2, 384)
    assert out.dtype == np.float32
