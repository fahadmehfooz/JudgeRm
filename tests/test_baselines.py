"""Offline tests for judgerm/baselines.py."""

from __future__ import annotations

import pandas as pd
import pytest

from judgerm.baselines import (
    best_of_n,
    evaluate_best_of_n,
    evaluate_self_consistency,
    mean_judge_score,
    retrospective_budget_forcing,
    self_consistency,
    summarize_accuracy,
)


def _traj_df() -> pd.DataFrame:
    """Two problems, 3 trajectories each. Pick wrong answers for the high-
    score trajectories on p1 to verify BoN *uses* the scorer (not just index)."""
    return pd.DataFrame([
        {"problem_id": "p1", "trajectory_id": 0, "final_answer": "10", "gold_answer": "10", "raw_output": "... \\boxed{10}"},
        {"problem_id": "p1", "trajectory_id": 1, "final_answer": "11", "gold_answer": "10", "raw_output": "... \\boxed{11}"},
        {"problem_id": "p1", "trajectory_id": 2, "final_answer": "12", "gold_answer": "10", "raw_output": "... \\boxed{12}"},
        {"problem_id": "p2", "trajectory_id": 0, "final_answer": "5", "gold_answer": "5", "raw_output": "\\boxed{5}"},
        {"problem_id": "p2", "trajectory_id": 1, "final_answer": "5", "gold_answer": "5", "raw_output": "\\boxed{5}"},
        {"problem_id": "p2", "trajectory_id": 2, "final_answer": "7", "gold_answer": "5", "raw_output": "\\boxed{7}"},
    ])


def _judge_df() -> pd.DataFrame:
    """mean_score: for p1, trajectory 0 gets the HIGHEST mean score, so BoN
    should pick it (and it happens to be the correct one, final_answer=10).
    For p2, trajectory 2 gets highest — but that's WRONG (final=7). So BoN
    on p2 should return the wrong answer — which lets the test assert that
    the scorer drove the selection, not the true label.
    """
    return pd.DataFrame([
        {"problem_id": "p1", "trajectory_id": 0, "step_id": 0, "mean_score": 0.95},
        {"problem_id": "p1", "trajectory_id": 1, "step_id": 0, "mean_score": 0.6},
        {"problem_id": "p1", "trajectory_id": 2, "step_id": 0, "mean_score": 0.4},
        {"problem_id": "p2", "trajectory_id": 0, "step_id": 0, "mean_score": 0.5},
        {"problem_id": "p2", "trajectory_id": 1, "step_id": 0, "mean_score": 0.6},
        {"problem_id": "p2", "trajectory_id": 2, "step_id": 0, "mean_score": 0.9},  # wrong traj but high
    ])


def test_best_of_n_uses_scorer_not_index():
    df = _traj_df()
    jd = _judge_df()
    # p1: tid=0 wins (score 0.95, correct)
    picked = best_of_n(df[df["problem_id"] == "p1"], lambda r: mean_judge_score(r, jd), n=3)
    assert picked["trajectory_id"] == 0
    assert picked["final_answer"] == "10"

    # p2: tid=2 wins (score 0.9, but wrong answer 7) — proves scorer drives pick
    picked = best_of_n(df[df["problem_id"] == "p2"], lambda r: mean_judge_score(r, jd), n=3)
    assert picked["trajectory_id"] == 2
    assert picked["final_answer"] == "7"


def test_self_consistency_majority_vote():
    df = _traj_df()
    # p2: answers = [5, 5, 7] → majority = 5
    assert self_consistency(df[df["problem_id"] == "p2"], n=3) == "5"
    # p1: answers = [10, 11, 12] → first-occurrence wins on ties = 10
    assert self_consistency(df[df["problem_id"] == "p1"], n=3) == "10"


def test_evaluate_best_of_n_sweeps_and_skips_underprovisioned():
    df = _traj_df()
    jd = _judge_df()
    out = evaluate_best_of_n(df, ns=(1, 2, 3, 4), judge_df=jd)
    # Each problem has 3 trajectories → n=4 should be skipped
    assert set(out["n"].unique()) == {1, 2, 3}
    # For p1 at n=1, BoN picks tid=0 (only option), correct.
    row_p1_n1 = out[(out["problem_id"] == "p1") & (out["n"] == 1)].iloc[0]
    assert row_p1_n1["correct"] is True or row_p1_n1["correct"] == 1
    # For p2 at n=3, BoN picks tid=2 (wrong).
    row_p2_n3 = out[(out["problem_id"] == "p2") & (out["n"] == 3)].iloc[0]
    assert row_p2_n3["correct"] is False or row_p2_n3["correct"] == 0


def test_evaluate_self_consistency_matches_expectations():
    df = _traj_df()
    out = evaluate_self_consistency(df, ns=(1, 3))
    row = out[(out["problem_id"] == "p2") & (out["n"] == 3)].iloc[0]
    assert row["final_answer"] == "5"
    assert bool(row["correct"]) is True


def test_retrospective_budget_forcing_truncates():
    df = pd.DataFrame([{
        "problem_id": "p1", "trajectory_id": 0,
        "raw_output": "A" * 200 + " \\boxed{42} " + "B" * 200,
        "gold_answer": "42",
    }])
    out = retrospective_budget_forcing(df, budgets=(10, 1000), chars_per_token=3.8)
    # At budget=10 tokens (char_cap=38) we truncate BEFORE the boxed answer
    # → no answer extracted → incorrect.
    small = out[out["budget"] == 10].iloc[0]
    assert small["final_answer"] == ""
    assert bool(small["correct"]) is False
    # At budget=1000 tokens the boxed answer is preserved.
    large = out[out["budget"] == 1000].iloc[0]
    assert large["final_answer"] == "42"
    assert bool(large["correct"]) is True


def test_summarize_accuracy_mean_and_count():
    df = pd.DataFrame([
        {"method": "a", "correct": True},
        {"method": "a", "correct": False},
        {"method": "b", "correct": True},
    ])
    out = summarize_accuracy(df, ["method"])
    a_row = out[out["method"] == "a"].iloc[0]
    assert float(a_row["accuracy"]) == 0.5
    assert int(a_row["n_obs"]) == 2
