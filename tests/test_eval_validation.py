"""Tests for judgerm/eval_validation.py — early-stop answer validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from judgerm.calibration import Calibrator
from judgerm.eval_validation import (
    extract_answer_at_step,
    summarize_early_stop,
    validate_early_stop,
)


def test_extract_answer_at_step_finds_boxed_in_prefix():
    steps = [
        "Let me compute.",
        "So the answer is \\boxed{42}.",
        "Verifying.",
    ]
    assert extract_answer_at_step(steps, stop_at_step=2) == "42"
    # Stopping before the boxed answer → no extraction
    assert extract_answer_at_step(steps, stop_at_step=1) == ""


def test_extract_answer_at_step_handles_hash_notation():
    steps = ["Adding: 3 + 5 = 8", "#### 8"]
    assert extract_answer_at_step(steps, stop_at_step=2) == "8"


def test_extract_answer_at_step_zero_stop_returns_empty():
    assert extract_answer_at_step(["step"], 0) == ""
    assert extract_answer_at_step([], 5) == ""


def _fit_toy_calibrator() -> Calibrator:
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 5, size=(200, 8)).astype(np.float32)
    y = (X[:, 0] > 3.5).astype(int)  # rating>3.5 → "correct"
    return Calibrator().fit(X, y)


def test_validate_early_stop_on_toy_frame():
    cal = _fit_toy_calibrator()
    # Two trajectories: one all-high-rating (should stop early, correct),
    # one all-low-rating (runs to end, still gets gold-matching final answer).
    traj_df = pd.DataFrame([
        {
            "problem_id": "p1", "trajectory_id": 0,
            "steps": ["First step.", "Second step \\boxed{10}.", "Third step more reasoning.", "So final is 10."],
            "final_answer": "10", "gold_answer": "10",
        },
        {
            "problem_id": "p2", "trajectory_id": 0,
            "steps": ["Step a.", "Step b.", "Step c.", "Step d. Answer: 7"],
            "final_answer": "7", "gold_answer": "7",
        },
    ])
    judge_df = pd.DataFrame([
        # p1: strong positive judge signal
        *[{"problem_id": "p1", "trajectory_id": 0, "step_id": i, "rating": 5} for i in range(4)],
        # p2: weak signal — controller should NOT stop early
        *[{"problem_id": "p2", "trajectory_id": 0, "step_id": i, "rating": 2} for i in range(4)],
    ])

    out = validate_early_stop(traj_df, judge_df, cal, threshold=0.7, stability_window=2)
    assert len(out) == 2

    p1 = out[out["problem_id"] == "p1"].iloc[0]
    p2 = out[out["problem_id"] == "p2"].iloc[0]

    # p1: calibrator should want to stop. Answer "10" is extractable from step 2
    # (contains \\boxed{10}), so early extraction succeeds and is correct.
    assert bool(p1["stopped_early"])
    assert p1["early_answer"] == "10"
    assert bool(p1["early_correct"])
    assert bool(p1["full_correct"])

    # p2: low ratings → controller runs to end. stopped_at_step == total_steps.
    assert not bool(p2["stopped_early"])
    assert p2["stopped_at_step"] == p2["total_steps"]


def test_summarize_early_stop_returns_headline_numbers():
    df = pd.DataFrame([
        {"stopped_early": True,  "full_correct": True,  "early_correct": True,  "early_answered": True,  "tokens_saved_ratio": 0.6},
        {"stopped_early": True,  "full_correct": True,  "early_correct": False, "early_answered": True,  "tokens_saved_ratio": 0.5},
        {"stopped_early": False, "full_correct": True,  "early_correct": False, "early_answered": False, "tokens_saved_ratio": 0.0},
        {"stopped_early": False, "full_correct": False, "early_correct": False, "early_answered": False, "tokens_saved_ratio": 0.0},
    ])
    s = summarize_early_stop(df)
    assert s["n"] == 4
    assert s["n_early_stopped"] == 2
    assert s["n_ran_to_end"] == 2
    assert s["full_accuracy"] == 0.75
    assert s["early_accuracy_on_stopped"] == 0.5
    assert s["mean_tokens_saved_on_stopped"] == 0.55
