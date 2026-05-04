"""Offline tests for judgerm/prm800k_baseline.py.

All tests mock the dataset download — we never touch the network. The label
mapping logic, frame builders, and end-to-end trainer/evaluator are exercised
on synthetic frames small enough to run in <2 sec.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from judgerm.calibration import Calibrator
from judgerm.features import FEATURE_NAMES
from judgerm.neural_prm import HashEmbedder, NeuralPRM, NeuralPRMConfig
from judgerm.prm800k_baseline import (
    NEUTRAL_JUDGE_RATING,
    PRM800K_BASELINE_VERSION,
    _github_jsonl_to_rows,
    _rating_to_label,
    build_prm800k_training_frame,
    download_prm800k,
    evaluate_on_judgerm,
    load_prm800k_labels,
    train_prm800k_calibrator,
    train_prm800k_neural,
)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_rating_to_label_maps_three_levels():
    assert _rating_to_label(-1) == 0.0
    assert _rating_to_label(0) == 0.5
    assert _rating_to_label(1) == 1.0


def test_rating_to_label_handles_nulls_and_out_of_range():
    assert _rating_to_label(None) is None
    assert _rating_to_label(2) is None       # out of {-1,0,1}
    assert _rating_to_label("foo") is None   # un-castable


def test_version_constant_present():
    # If someone changes label semantics, they should bump the version too.
    assert PRM800K_BASELINE_VERSION


# ---------------------------------------------------------------------------
# load_prm800k_labels — synthetic parquet, no network
# ---------------------------------------------------------------------------


def _toy_prm800k_parquet(tmp_path: Path) -> Path:
    """Build a tiny PRM800K-shaped parquet — same columns as HF mirror."""
    df = pd.DataFrame([
        {"instruction": "What is 1+1?", "responses": ["First, addition."],
         "next_response": "1 + 1 = 2.", "answer": "2",
         "is_human_response": False, "is_solution": True,
         "is_preferred_response": True, "rating": 1},
        {"instruction": "What is 1+1?", "responses": ["First, addition."],
         "next_response": "1 + 1 = 3.", "answer": "3",
         "is_human_response": False, "is_solution": False,
         "is_preferred_response": False, "rating": -1},
        {"instruction": "What is 2*3?", "responses": [],
         "next_response": "Multiply 2 by 3.", "answer": None,
         "is_human_response": False, "is_solution": False,
         "is_preferred_response": True, "rating": 0},
        # Null rating — should be dropped.
        {"instruction": "What is 5-2?", "responses": [],
         "next_response": "Subtract.", "answer": None,
         "is_human_response": False, "is_solution": False,
         "is_preferred_response": False, "rating": None},
    ])
    p = tmp_path / "prm800k.parquet"
    df.to_parquet(p, index=False)
    return p


def test_load_prm800k_labels_columns_and_filtering(tmp_path):
    p = _toy_prm800k_parquet(tmp_path)
    out = load_prm800k_labels(p)
    # Null-rating row dropped (4 in → 3 out).
    assert len(out) == 3
    # Schema contract.
    expected_cols = {"problem_id", "step_id", "problem_text",
                     "prior_steps_text", "step_text", "step_label"}
    assert expected_cols.issubset(set(out.columns))
    # Label values in [0, 1].
    assert set(out["step_label"].unique()).issubset({0.0, 0.5, 1.0})
    # Same problem text → same problem_id (deterministic hash).
    pids = out[out["problem_text"] == "What is 1+1?"]["problem_id"].unique()
    assert len(pids) == 1
    # step_id is len(prior_steps).
    row_with_prior = out[out["step_text"] == "1 + 1 = 2."].iloc[0]
    assert row_with_prior["step_id"] == 1
    row_no_prior = out[out["step_text"] == "Multiply 2 by 3."].iloc[0]
    assert row_no_prior["step_id"] == 0


def test_load_prm800k_labels_max_rows_cap(tmp_path):
    p = _toy_prm800k_parquet(tmp_path)
    out = load_prm800k_labels(p, max_rows=2)
    # Stratified sample: shouldn't lose all of any label class with cap=2 on 3.
    assert 1 <= len(out) <= 3


# ---------------------------------------------------------------------------
# Frame builder
# ---------------------------------------------------------------------------


def test_build_prm800k_training_frame_schema(tmp_path):
    tidy = load_prm800k_labels(_toy_prm800k_parquet(tmp_path))
    frame = build_prm800k_training_frame(tidy)
    expected = {"problem_id", "trajectory_id", "step_id", "step_text",
                "judge_score", "hand_features", "label"}
    assert expected.issubset(set(frame.columns))
    # hand_features = 8-dim vector matching FEATURE_NAMES.
    hf0 = frame.iloc[0]["hand_features"]
    assert isinstance(hf0, np.ndarray)
    assert hf0.shape == (len(FEATURE_NAMES),)
    # judge_score is the placeholder = NEUTRAL_JUDGE_RATING / 5.
    assert all(abs(s - NEUTRAL_JUDGE_RATING / 5.0) < 1e-6 for s in frame["judge_score"])
    # All rows have trajectory_id = 0 (synthesized).
    assert (frame["trajectory_id"] == 0).all()


# ---------------------------------------------------------------------------
# download_prm800k — mocked HF + GitHub paths
# ---------------------------------------------------------------------------


def test_download_uses_cache_when_present(tmp_path):
    """If prm800k.parquet exists in out_dir, return cache without re-downloading."""
    out = tmp_path / "cache"
    out.mkdir()
    cached = pd.DataFrame([{"rating": 1, "instruction": "x", "responses": [],
                            "next_response": "y"}])
    cached.to_parquet(out / "prm800k.parquet", index=False)

    status = download_prm800k(out)
    assert status.source == "cache"
    assert status.n_rows == 1
    assert status.path == out / "prm800k.parquet"


def test_download_falls_back_to_stub_when_both_sources_fail(tmp_path):
    """If HF + GitHub both fail, return source='stub' (don't raise)."""
    out = tmp_path / "cache"

    # Patch the HF loader inside the function's namespace.
    def _hf_boom(*a, **kw):
        raise RuntimeError("simulated HF failure")

    def _gh_boom(*a, **kw):
        raise RuntimeError("simulated GH failure")

    with patch("datasets.load_dataset", _hf_boom), \
         patch("urllib.request.urlretrieve", _gh_boom):
        status = download_prm800k(out)

    assert status.source == "stub"
    assert status.n_rows == 0
    assert status.error is not None


def test_download_writes_parquet_when_hf_succeeds(tmp_path):
    """When HF returns a fake dataset dict, we should serialise it to parquet
    and report source='huggingface'."""
    out = tmp_path / "cache"

    fake_df = pd.DataFrame([
        {"instruction": "Q1", "responses": [], "next_response": "step",
         "answer": None, "is_human_response": False, "is_solution": False,
         "is_preferred_response": True, "rating": 1},
    ])

    class _FakeSplit:
        def __init__(self, df):
            self._df = df
        def to_pandas(self):
            return self._df.copy()

    class _FakeDS(dict):
        pass

    fake_ds = _FakeDS({"train": _FakeSplit(fake_df)})

    with patch("datasets.load_dataset", lambda *a, **kw: fake_ds):
        status = download_prm800k(out)

    assert status.source == "huggingface"
    assert status.n_rows == 1
    assert (out / "prm800k.parquet").exists()


# ---------------------------------------------------------------------------
# GitHub JSONL reshaper
# ---------------------------------------------------------------------------


def test_github_jsonl_to_rows_extracts_per_completion_ratings():
    obj = {
        "question": {"problem": "Solve x.", "ground_truth_answer": "1"},
        "label": {"steps": [
            {"completions": [
                {"text": "Try x=1.", "rating": 1, "source": "human"},
                {"text": "Try x=2.", "rating": -1, "source": "model"},
                {"text": "Try x=3.", "rating": 0, "source": "model"},
                {"text": "Junk.", "rating": None, "source": "model"},  # dropped
            ], "chosen_completion": 0},
            {"completions": [
                {"text": "Conclude x=1.", "rating": 1, "source": "model"},
            ], "chosen_completion": 0},
        ]},
    }
    rows = _github_jsonl_to_rows(obj, source_split="phase1_train.jsonl")
    # 3 rated rows in step 0 + 1 rated row in step 1 = 4
    assert len(rows) == 4
    # Prior steps for step 1 = ["Try x=1."]
    step1 = [r for r in rows if r["next_response"] == "Conclude x=1."][0]
    assert step1["responses"] == ["Try x=1."]
    assert step1["rating"] == 1
    # All ratings ∈ {-1, 0, 1}.
    assert set(r["rating"] for r in rows).issubset({-1, 0, 1})


# ---------------------------------------------------------------------------
# Trainers (end-to-end smoke; HashEmbedder for speed)
# ---------------------------------------------------------------------------


def _balanced_tidy_frame(n: int = 60) -> pd.DataFrame:
    """Build a tidy PRM800K-shaped frame with balanced labels and learnable
    signal (longer steps → higher label) so training tests don't flake."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        # Alternate label classes; correlate step_text length with label.
        label_idx = i % 3
        step_label = [0.0, 0.5, 1.0][label_idx]
        n_words = 5 + int(step_label * 30) + rng.integers(0, 5)
        step_text = " ".join(["word"] * n_words)
        rows.append({
            "problem_id": f"prm800k-toy-{i:03d}",
            "step_id": i % 4,
            "problem_text": f"Problem {i % 10}",
            "prior_steps_text": "",
            "step_text": step_text,
            "step_label": step_label,
        })
    return pd.DataFrame(rows)


def test_train_prm800k_calibrator_smoke():
    tidy = _balanced_tidy_frame(60)
    cal = train_prm800k_calibrator(tidy)
    assert isinstance(cal, Calibrator)
    # Calibrator can predict — basic shape contract.
    frame = build_prm800k_training_frame(tidy)
    X = np.stack(frame["hand_features"].tolist()).astype(np.float32)
    probs = cal.predict_proba(X)
    assert probs.shape == (len(tidy),)
    assert ((probs >= 0) & (probs <= 1)).all()


def test_train_prm800k_calibrator_rejects_degenerate_labels():
    """Pure-positive label set should raise — calibrator can't fit binary."""
    tidy = pd.DataFrame([
        {"problem_id": f"p{i}", "step_id": 0, "problem_text": "x",
         "prior_steps_text": "", "step_text": "step",
         "step_label": 1.0} for i in range(10)
    ])
    with pytest.raises(ValueError, match="degenerate"):
        train_prm800k_calibrator(tidy)


def test_train_prm800k_neural_smoke():
    tidy = _balanced_tidy_frame(60)
    cfg = NeuralPRMConfig(max_epochs=4, patience=2, batch_size=16,
                          hidden_sizes=(16,))
    prm = train_prm800k_neural(tidy, config=cfg, embedder=HashEmbedder(dim=16))
    assert isinstance(prm, NeuralPRM)
    assert prm.head is not None


# ---------------------------------------------------------------------------
# evaluate_on_judgerm
# ---------------------------------------------------------------------------


def _judgerm_eval_frame(n: int = 30) -> pd.DataFrame:
    """Synthetic JudgeRM-shaped per-step frame (matches NeuralPRM input
    schema) so we can score a PRM800K-trained model on it."""
    from judgerm.features import step_features

    rng = np.random.default_rng(42)
    rows = []
    for i in range(n):
        sid = i % 5
        text = f"trajectory step {i} " + " ".join(["t"] * (5 + i % 7))
        js = float(rng.uniform(0, 1))
        hf = step_features(text, sid, judge_rating=js * 4 + 1, total_steps_hint=5)
        rows.append({
            "problem_id": f"jp-{i // 5}",
            "trajectory_id": 0,
            "step_id": sid,
            "step_text": text,
            "judge_score": js,
            "hand_features": hf,
            "label": float(rng.integers(0, 2)),
        })
    return pd.DataFrame(rows)


def test_evaluate_on_judgerm_with_calibrator():
    tidy = _balanced_tidy_frame(60)
    cal = train_prm800k_calibrator(tidy)
    eval_frame = _judgerm_eval_frame(30)
    metrics = evaluate_on_judgerm(cal, eval_frame)
    assert metrics.n == 30
    assert 0.0 <= metrics.ece <= 1.0
    assert 0.0 <= metrics.brier <= 1.0
    assert 0.0 <= metrics.auc <= 1.0


def test_evaluate_on_judgerm_with_neural():
    tidy = _balanced_tidy_frame(60)
    cfg = NeuralPRMConfig(max_epochs=4, patience=2, batch_size=16,
                          hidden_sizes=(16,))
    prm = train_prm800k_neural(tidy, config=cfg, embedder=HashEmbedder(dim=16))
    eval_frame = _judgerm_eval_frame(30)
    metrics = evaluate_on_judgerm(prm, eval_frame)
    assert metrics.n == 30


def test_evaluate_on_judgerm_rejects_unknown_prm():
    eval_frame = _judgerm_eval_frame(5)
    with pytest.raises(TypeError, match="Unsupported PRM type"):
        evaluate_on_judgerm("not a PRM", eval_frame)
