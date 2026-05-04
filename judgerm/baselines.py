"""Inference-time baselines: budget forcing, best-of-N, self-consistency.

These are the bread-and-butter baselines reviewers expect when anything
claims "better accuracy per token" on reasoning benchmarks. Implementing
them carefully — same trajectories, same eval — is what makes the
comparison fair.

Three baselines:

1. **Budget forcing (s1)**: generate with fixed `max_tokens` ∈ {512, 1024,
   2048, 4096}. At each budget, score accuracy + tokens used. Produces a
   cost-accuracy Pareto curve.

2. **Best-of-N with judge scorer**: given N trajectories for the same
   problem, pick the one with highest judge-ensemble score. Compare to
   just picking trajectory #0 (no selection).

3. **Self-consistency**: given N trajectories, majority-vote on the final
   answer. Classic Wang et al. 2022 — the strongest zero-shot compute-
   scaling baseline.

Design notes:
  * best_of_n and self_consistency operate on *already-generated*
    trajectories, so once D1-A's 10K parquet lands, no new GPU time is
    needed. That's a deliberate cost-save.
  * budget_forced_decode requires fresh generation at each budget, but
    `retrospective_budget_forcing` lets us approximate it from existing
    trajectories by truncating at token counts.
"""

from __future__ import annotations

import asyncio
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from openai import AsyncOpenAI

from judgerm.step_labels_mc import answers_match
from judgerm.trajectories import (
    REASONING_USER_PROMPT,
    extract_final_answer,
)


# ---------------------------------------------------------------------------
# Budget forcing (s1-style)
# ---------------------------------------------------------------------------


DEFAULT_BUDGETS: tuple[int, ...] = (512, 1024, 2048, 4096)


@dataclass
class BudgetForcingResult:
    problem_id: str
    gold_answer: str
    budget: int
    final_answer: str
    correct: bool
    completion_tokens: int
    raw_output_len: int


async def budget_forced_decode(
    client: AsyncOpenAI,
    model: str,
    problem_id: str,
    problem_text: str,
    gold_answer: str,
    budget_tokens: int,
    temperature: float = 0.0,
) -> BudgetForcingResult:
    """Single greedy generation capped at `budget_tokens`. Reflects s1: the
    model is *forced* to conclude within the budget. We extract the final
    answer from whatever it produced (possibly truncated)."""
    resp = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": REASONING_USER_PROMPT.format(problem=problem_text)}],
        max_tokens=budget_tokens,
        temperature=temperature,
    )
    choice = resp.choices[0]
    raw = choice.message.content or ""
    n_tokens = int(getattr(resp.usage, "completion_tokens", 0) or 0)
    ans = extract_final_answer(raw)
    return BudgetForcingResult(
        problem_id=problem_id,
        gold_answer=gold_answer,
        budget=budget_tokens,
        final_answer=ans,
        correct=answers_match(ans, gold_answer),
        completion_tokens=n_tokens,
        raw_output_len=len(raw),
    )


async def evaluate_budget_forcing(
    client: AsyncOpenAI,
    model: str,
    problems: list[dict],
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    concurrency: int = 8,
    temperature: float = 0.0,
) -> pd.DataFrame:
    """Evaluate the same `problems` at each budget. `problems` is a list of
    dicts with keys {problem_id, problem_text, gold_answer}.
    """
    sem = asyncio.Semaphore(concurrency)

    async def _one(p: dict, b: int) -> Optional[BudgetForcingResult]:
        async with sem:
            try:
                return await budget_forced_decode(
                    client, model,
                    p["problem_id"], p["problem_text"], p["gold_answer"],
                    b, temperature=temperature,
                )
            except Exception as e:
                print(f"[warn] budget={b} {p['problem_id']}: {type(e).__name__}: {e}")
                return None

    tasks = [_one(p, b) for p in problems for b in budgets]
    results = await asyncio.gather(*tasks)
    rows = [r.__dict__ for r in results if r is not None]
    return pd.DataFrame(rows)


def retrospective_budget_forcing(
    trajectory_df: pd.DataFrame,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    chars_per_token: float = 3.8,
) -> pd.DataFrame:
    """Approximate s1 budget forcing from already-generated trajectories by
    truncating each `raw_output` at ~budget tokens and re-extracting the
    answer. Cheap-and-dirty but captures the "forced to conclude early"
    dynamic. chars_per_token=3.8 ≈ R1-Distill tokenizer empirical avg.
    """
    rows: list[dict] = []
    for _, t in trajectory_df.iterrows():
        raw = str(t.get("raw_output", ""))
        gold = str(t.get("gold_answer", ""))
        pid = t["problem_id"]
        tid = int(t.get("trajectory_id", 0))
        for b in budgets:
            char_cap = int(b * chars_per_token)
            truncated = raw[:char_cap]
            ans = extract_final_answer(truncated)
            rows.append({
                "problem_id": pid,
                "trajectory_id": tid,
                "budget": b,
                "final_answer": ans,
                "correct": answers_match(ans, gold),
                "gold_answer": gold,
                "char_cap": char_cap,
                "raw_output_len": len(raw),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Best-of-N + self-consistency
# ---------------------------------------------------------------------------


TrajectoryScorer = Callable[[dict], float]


def mean_judge_score(traj_row: dict, judge_df: Optional[pd.DataFrame] = None) -> float:
    """Default scorer: mean ensemble judge score across all steps of this
    trajectory (looked up in judge_df). Higher = better.
    """
    if judge_df is None:
        return 0.0
    mask = (
        (judge_df["problem_id"] == traj_row["problem_id"])
        & (judge_df["trajectory_id"] == traj_row["trajectory_id"])
    )
    sub = judge_df[mask]
    if len(sub) == 0:
        return 0.0
    score_col = "mean_score" if "mean_score" in sub.columns else "rating"
    vals = sub[score_col].dropna().astype(float).to_numpy()
    if "rating" in sub.columns and score_col == "rating":
        vals = (vals - 1) / 4.0
    return float(vals.mean()) if len(vals) else 0.0


def best_of_n(
    trajectories_for_problem: pd.DataFrame,
    scorer: TrajectoryScorer,
    n: int,
) -> dict:
    """Given all trajectories for ONE problem, pick the top-scoring one out
    of the first `n`. Returns the selected trajectory row as a dict.
    """
    head = trajectories_for_problem.head(n).reset_index(drop=True)
    if len(head) == 0:
        raise ValueError("no trajectories to choose from")
    scores = head.apply(lambda r: scorer(r.to_dict()), axis=1)
    best_idx = int(np.argmax(scores.to_numpy()))
    picked = head.iloc[best_idx].to_dict()
    picked["_bon_score"] = float(scores.iloc[best_idx])
    picked["_bon_n"] = n
    return picked


def self_consistency(trajectories_for_problem: pd.DataFrame, n: int) -> str:
    """Given all trajectories for ONE problem, return the majority-vote
    final answer across the first `n`. Ties broken by first-occurrence.
    """
    head = trajectories_for_problem.head(n)
    answers = [str(a).strip() for a in head["final_answer"].tolist() if str(a).strip()]
    if not answers:
        return ""
    counts = Counter(answers)
    # Counter.most_common preserves insertion order on ties (Python 3.7+).
    return counts.most_common(1)[0][0]


def evaluate_best_of_n(
    trajectories: pd.DataFrame,
    ns: tuple[int, ...] = (1, 2, 4, 8),
    judge_df: Optional[pd.DataFrame] = None,
    scorer: Optional[TrajectoryScorer] = None,
) -> pd.DataFrame:
    """Evaluate BoN accuracy across a sweep of N. Groups trajectories by
    problem_id; requires at least `max(ns)` trajectories per problem to be
    meaningful.
    """
    if scorer is None:
        scorer = lambda row: mean_judge_score(row, judge_df)

    rows: list[dict] = []
    for pid, group in trajectories.groupby("problem_id"):
        gold = str(group.iloc[0]["gold_answer"])
        group = group.sort_values("trajectory_id").reset_index(drop=True)
        for n in ns:
            if len(group) < n:
                continue
            picked = best_of_n(group, scorer, n)
            rows.append({
                "problem_id": pid,
                "n": n,
                "picked_trajectory_id": int(picked["trajectory_id"]),
                "final_answer": str(picked.get("final_answer", "")),
                "gold_answer": gold,
                "correct": answers_match(str(picked.get("final_answer", "")), gold),
                "score": float(picked.get("_bon_score", 0.0)),
            })
    return pd.DataFrame(rows)


def evaluate_self_consistency(
    trajectories: pd.DataFrame,
    ns: tuple[int, ...] = (1, 2, 4, 8),
) -> pd.DataFrame:
    """Evaluate self-consistency (majority vote) accuracy across a sweep of N."""
    rows: list[dict] = []
    for pid, group in trajectories.groupby("problem_id"):
        gold = str(group.iloc[0]["gold_answer"])
        group = group.sort_values("trajectory_id").reset_index(drop=True)
        for n in ns:
            if len(group) < n:
                continue
            ans = self_consistency(group, n)
            rows.append({
                "problem_id": pid,
                "n": n,
                "final_answer": ans,
                "gold_answer": gold,
                "correct": answers_match(ans, gold),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------


def summarize_accuracy(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Group by `group_cols` and emit accuracy + count.

    `correct` must be bool/int. The count column is named `n_obs` (not `n`)
    so it doesn't collide with a group key called `n` (BoN/self-consistency
    sweeps both produce that).
    """
    return (
        df.groupby(group_cols)
        .agg(accuracy=("correct", "mean"), n_obs=("correct", "size"))
        .reset_index()
    )
