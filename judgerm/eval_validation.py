"""Validation helpers for the "accuracy preserved when stopping early" claim.

The existing retrospective_stop controller tells us WHERE we'd stop. But
that alone doesn't prove the early-stopped trajectory would still be correct
— in a real deployment, stopping at step K means the model never emitted its
final answer, and we'd need an extractor to commit to one.

This module provides two honest approximations:

  1. `extract_answer_at_step(row, k)` — given a trajectory row and a stop
     point, try to extract an answer from the reasoning text up to and
     including step k. Returns the extracted answer (empty if none).

  2. `validate_early_stop(traj_df, judge_df, calibrator, threshold, ...)` —
     runs the retrospective controller, re-extracts the answer at each
     stop point, and emits a DataFrame with per-trajectory columns:
         full_correct     (did the completed trajectory match gold?)
         early_correct    (did the extracted-at-stop answer match gold?)
         early_answered   (did extraction find any answer at all?)
         stopped_early    (did the controller stop before the end?)
         tokens_saved_ratio, confidence_at_stop, ...

     Paper claim "accuracy preserved when stopping early" reduces to:
     the conditional accuracy   P(early_correct | stopped_early)   should
     match the unconditional   P(full_correct)   on the same set.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Optional

import pandas as pd
from openai import AsyncOpenAI

from judgerm.calibration import Calibrator
from judgerm.controller import retrospective_stop
from judgerm.step_labels_mc import answers_match
from judgerm.trajectories import REASONING_USER_PROMPT, extract_final_answer


@dataclass
class EarlyStopRow:
    problem_id: str
    trajectory_id: int
    gold_answer: str
    full_answer: str
    full_correct: bool
    early_answer: str
    early_answered: bool
    early_correct: bool
    stopped_at_step: int
    total_steps: int
    stopped_early: bool
    tokens_saved_ratio: float
    confidence_at_stop: float
    threshold: float


def extract_answer_at_step(steps: list[str], stop_at_step: int) -> str:
    """Extract a final answer from the reasoning prefix `steps[:stop_at_step]`.

    We look for boxed / hash-marked / last-number patterns in the joined
    prefix. If nothing matches we return empty string. This simulates "what
    would a deployed extractor see if it had to commit now?"

    Note: stop_at_step is the 1-indexed stop point matching
    ControllerDecision.stopped_at_step (N means "ran to end").
    """
    if stop_at_step <= 0 or not steps:
        return ""
    prefix_text = "\n\n".join(steps[:stop_at_step])
    return extract_final_answer(prefix_text)


def _lookup_ratings(judge_df: pd.DataFrame, pid: str, tid: int, n_steps: int,
                    rating_col: str) -> list[float]:
    """Index judge_df by (pid, tid) and return a rating-per-step list, defaulting
    to 3.0 (neutral) on missing rows."""
    sub = judge_df[(judge_df["problem_id"] == pid) & (judge_df["trajectory_id"] == tid)]
    by_step = {int(r.step_id): r for r in sub.itertuples()}
    out: list[float] = []
    for i in range(n_steps):
        r = by_step.get(i)
        if r is None:
            out.append(3.0)
            continue
        val = getattr(r, rating_col, None)
        out.append(float(val) if val is not None and not pd.isna(val) else 3.0)
    return out


def validate_early_stop(
    traj_df: pd.DataFrame,
    judge_df: pd.DataFrame,
    calibrator: Calibrator,
    threshold: float = 0.8,
    stability_window: int = 2,
    rating_col: Optional[str] = None,
) -> pd.DataFrame:
    """Per-trajectory: run controller, extract early answer, compare.

    `rating_col` — which column of judge_df to use as the step score. Auto-
    detects: "rating" (single-judge MVP parquets) or "mean_rating" (ensemble)
    or "mean_score" (ensemble in [0,1]; will be rescaled to 1..5).
    """
    if rating_col is None:
        for c in ("rating", "mean_rating", "mean_score"):
            if c in judge_df.columns:
                rating_col = c
                break
        if rating_col is None:
            raise KeyError(
                "judge_df has no rating/mean_rating/mean_score column; "
                "pass rating_col explicitly"
            )

    rows: list[EarlyStopRow] = []
    for _, t in traj_df.iterrows():
        steps = list(t["steps"])
        if not steps:
            continue
        pid = t["problem_id"]
        tid = int(t["trajectory_id"])
        gold = str(t["gold_answer"]).strip()
        full_ans = str(t.get("final_answer", "")).strip()

        ratings = _lookup_ratings(judge_df, pid, tid, len(steps), rating_col)
        # If the column is a [0,1] score, expand back to 1..5 for features.py.
        if rating_col == "mean_score":
            ratings = [r * 4 + 1 for r in ratings]

        decision = retrospective_stop(
            calibrator, steps, ratings,
            threshold=threshold, stability_window=stability_window,
        )

        early_ans = extract_answer_at_step(steps, decision.stopped_at_step)
        rows.append(EarlyStopRow(
            problem_id=pid,
            trajectory_id=tid,
            gold_answer=gold,
            full_answer=full_ans,
            full_correct=answers_match(full_ans, gold),
            early_answer=early_ans,
            early_answered=bool(early_ans),
            early_correct=answers_match(early_ans, gold),
            stopped_at_step=decision.stopped_at_step,
            total_steps=decision.total_steps,
            stopped_early=decision.stable_prediction,
            tokens_saved_ratio=decision.tokens_saved_ratio,
            confidence_at_stop=decision.confidence_at_stop,
            threshold=threshold,
        ))

    return pd.DataFrame([r.__dict__ for r in rows])


# ---------------------------------------------------------------------------
# Honest answer reconstruction (budget-extension)
# ---------------------------------------------------------------------------
#
# Why we need this: the naive `extract_answer_at_step` loses ~70 pp accuracy
# vs full-trajectory because R1-Distill emits the answer AFTER </think>, in
# the post-think summary block. Stopping mid-think means the answer was
# never written. The honest deployment trick: re-prompt the model with the
# partial reasoning + "Now give the final answer" and let it commit in a
# small fixed budget (~80 tokens). This is what the streaming controller
# does in production, so it's also what we benchmark.


ANSWER_RECONSTRUCTION_SYSTEM_PROMPT = (
    "You are a precise math assistant. Given a problem and a partial "
    "reasoning chain, commit to the final numeric answer in the exact "
    "format \\boxed{ANSWER}. Reply with only one short sentence ending "
    "in the boxed answer."
)


async def reconstruct_answer_at_step(
    client: AsyncOpenAI,
    model: str,
    problem_text: str,
    steps: list[str],
    stop_at_step: int,
    max_reconstruction_tokens: int = 80,
) -> str:
    """Ask the model to commit to a final answer given the partial reasoning
    prefix. Returns the extracted answer (empty string on failure).

    This is the inference-time reality of "stop at step K and report an
    answer". The cost is ~50-80 extra output tokens — usually <5% of the
    saved tokens, so the net token-saving claim holds.
    """
    if stop_at_step <= 0 or not steps:
        return ""
    prefix = "\n\n".join(steps[:stop_at_step])
    messages = [
        {"role": "system", "content": ANSWER_RECONSTRUCTION_SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Problem:\n{problem_text}\n\n"
            f"Partial reasoning so far:\n{prefix}\n\n"
            "Now state the final answer."
        )},
    ]
    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=max_reconstruction_tokens,
        )
        raw = resp.choices[0].message.content or ""
    except Exception as e:
        print(f"[warn] reconstruction failed: {type(e).__name__}: {e}")
        return ""
    return extract_final_answer(raw)


async def validate_early_stop_with_reconstruction(
    traj_df: pd.DataFrame,
    judge_df: pd.DataFrame,
    calibrator: Calibrator,
    client: AsyncOpenAI,
    extractor_model: str,
    threshold: float = 0.8,
    stability_window: int = 2,
    rating_col: Optional[str] = None,
    concurrency: int = 8,
    max_reconstruction_tokens: int = 80,
) -> pd.DataFrame:
    """Like validate_early_stop, but uses the model itself to reconstruct
    the answer at the stop point. Higher cost (one extra API call per
    early-stopped trajectory) but accurately measures real deployment.
    """
    base = validate_early_stop(
        traj_df, judge_df, calibrator,
        threshold=threshold, stability_window=stability_window,
        rating_col=rating_col,
    )
    # Map (problem_id, trajectory_id) → steps from the trajectory frame.
    steps_lookup = {
        (t["problem_id"], int(t["trajectory_id"])): list(t["steps"])
        for _, t in traj_df.iterrows()
    }
    text_lookup = {
        (t["problem_id"], int(t["trajectory_id"])): t["problem_text"]
        for _, t in traj_df.iterrows()
    }

    sem = asyncio.Semaphore(concurrency)

    async def _reconstruct(row_idx: int) -> tuple[int, str]:
        row = base.iloc[row_idx]
        if not bool(row["stopped_early"]):
            return row_idx, ""  # ran to end, no reconstruction needed
        key = (row["problem_id"], int(row["trajectory_id"]))
        steps = steps_lookup.get(key, [])
        problem_text = text_lookup.get(key, "")
        async with sem:
            ans = await reconstruct_answer_at_step(
                client, extractor_model, problem_text, steps,
                int(row["stopped_at_step"]),
                max_reconstruction_tokens=max_reconstruction_tokens,
            )
        return row_idx, ans

    results = asyncio.run(asyncio.gather(*(_reconstruct(i) for i in range(len(base))))) \
        if not asyncio.get_event_loop().is_running() \
        else None
    if results is None:
        # Already in an event loop (e.g. Jupyter): caller should `await` instead.
        raise RuntimeError(
            "validate_early_stop_with_reconstruction must be awaited in an event loop"
        )

    base = base.copy()
    base["reconstructed_answer"] = ""
    base["reconstructed_correct"] = False
    for idx, ans in results:
        base.at[idx, "reconstructed_answer"] = ans
        gold = str(base.at[idx, "gold_answer"]).strip()
        if ans:
            base.at[idx, "reconstructed_correct"] = answers_match(ans, gold)
    return base


def summarize_early_stop(df: pd.DataFrame) -> dict:
    """Paper-ready summary. Returns a dict with the headline numbers."""
    n = len(df)
    if n == 0:
        return {"n": 0}
    early = df[df["stopped_early"] == True]  # noqa: E712
    late = df[df["stopped_early"] == False]  # noqa: E712

    out = {
        "n": n,
        "n_early_stopped": int(len(early)),
        "n_ran_to_end": int(len(late)),
        "full_accuracy": float(df["full_correct"].mean()),
        "early_accuracy_all": float(df["early_correct"].mean()),
        "early_accuracy_on_stopped": float(early["early_correct"].mean()) if len(early) else 0.0,
        "early_answered_on_stopped": float(early["early_answered"].mean()) if len(early) else 0.0,
        "full_accuracy_on_stopped": float(early["full_correct"].mean()) if len(early) else 0.0,
        "mean_tokens_saved_all": float(df["tokens_saved_ratio"].mean()),
        "mean_tokens_saved_on_stopped": float(early["tokens_saved_ratio"].mean()) if len(early) else 0.0,
    }
    if "reconstructed_correct" in df.columns and len(early):
        out["reconstructed_accuracy_on_stopped"] = float(early["reconstructed_correct"].mean())
    return out
