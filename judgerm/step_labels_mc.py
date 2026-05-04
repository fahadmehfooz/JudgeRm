"""Monte-Carlo-rollout step labeling (Math-Shepherd / OmegaPRM style).

Why this module exists — it fixes the deepest reviewer kill-switch in the
MVP: we were inheriting *trajectory-level* correctness onto every step. A
late-error trajectory punished every early (correct!) step equally. MC
rollout produces real-valued per-step labels:

  For each step k in a trajectory:
    1. Reconstruct the prefix  steps[0..k]
    2. Sample K continuations from the reasoning model (temp ~0.8)
    3. Extract each continuation's final answer
    4. mc_label[k] = fraction of continuations that reach gold_answer

A step that leads to correct answers from 3/4 rollouts gets label 0.75;
one that leads to 0/4 gets 0.0 even if the final trajectory happened to
recover. This is the Math-Shepherd (Wang et al. 2024) / OmegaPRM (Luo et
al. 2024) supervision recipe.

Storage — parquet at data/raw/step_labels_mc.parquet:
  problem_id, trajectory_id, step_id, mc_label, mc_k, mc_correct_count,
  rollout_model, rollout_temperature, mc_version, gold_answer, prefix_n_steps

Resumable: dedup by (problem_id, trajectory_id, step_id, mc_version). Re-running
skips already-labeled (traj, step) pairs at the current version.

Continuation mechanism: we use vLLM's OpenAI-compat chat endpoint with the
`continue_final_message` extra param — the assistant message is a pre-filled
<think> prefix, and the model continues from it. This preserves prefix-cache
hits (big throughput win) and matches how R1-Distill actually continues its
own thinking. Falls back to a user-message-embedded prefix if the server
rejects the extra param.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    RateLimitError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from judgerm.trajectories import (
    REASONING_USER_PROMPT,
    extract_final_answer,
)

# Bump whenever the rollout prompt, continuation mechanism, or answer-matcher
# semantics change. Downstream labels are not comparable across versions.
MC_VERSION = "v1"

# NotFoundError + InternalServerError ride out Azure cold restarts (~3-5 min).
_RETRYABLE_EXC = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    NotFoundError,
    InternalServerError,
)

DEFAULT_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
DEFAULT_API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")
DEFAULT_ROLLOUT_MODEL = os.environ.get(
    "ROLLOUT_MODEL", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
)


# ----------------------------------------------------------------------------
# Answer matching
# ----------------------------------------------------------------------------


_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _normalize_answer(s: str) -> str:
    """Strip whitespace, $, commas, trailing punctuation. Pure-numeric answers
    are reduced to a canonical digit string (preserving sign and decimals).
    """
    if s is None:
        return ""
    s = s.strip().strip("$").strip()
    s = s.replace(",", "").rstrip(".,")
    # Collapse "1/2" style unchanged; strip surrounding braces/parens.
    s = s.strip("{}() ")
    return s


def answers_match(pred: str, gold: str) -> bool:
    """Exact string match after normalization; numeric fallback for GSM8K-style
    integer/float answers. MATH-500 needs sympy equivalence — that's a followup
    (tracked in PAPER_PLAN Day 5 buffer).
    """
    p, g = _normalize_answer(pred), _normalize_answer(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    # Numeric fallback: both parse as numbers and are equal.
    try:
        return float(p) == float(g)
    except ValueError:
        return False


# ----------------------------------------------------------------------------
# Prefix construction
# ----------------------------------------------------------------------------


def _join_prefix_steps(steps: list[str]) -> str:
    """Rebuild the <think> body up to (and including) the last prefix step.

    We join with double newlines because that's the segmenter's splitter
    (`segment_steps` in trajectories.py). Round-trip fidelity: a trajectory
    re-segmented from this joined form produces the same steps.
    """
    return "\n\n".join(s.strip() for s in steps)


def build_prefix_chat(problem: str, prefix_steps: list[str]) -> list[dict]:
    """Build chat messages whose last assistant turn ends mid-<think>.

    The server is expected to continue this assistant message (via
    `continue_final_message=True` extra body). The prefix is framed so the
    model naturally continues thinking, then emits </think> and the answer.
    """
    assistant_prefix = "<think>\n" + _join_prefix_steps(prefix_steps)
    # Ensure there's a trailing blank line so the model treats the next token
    # as the start of a fresh step — matches the segmenter's double-newline
    # convention.
    if not assistant_prefix.endswith("\n\n"):
        assistant_prefix = assistant_prefix + "\n\n"
    return [
        {"role": "user", "content": REASONING_USER_PROMPT.format(problem=problem)},
        {"role": "assistant", "content": assistant_prefix},
    ]


def build_prefix_fallback_chat(problem: str, prefix_steps: list[str]) -> list[dict]:
    """Fallback when the server rejects `continue_final_message`: embed the
    prefix in the user message and ask the model to continue. Less faithful
    (no prefix cache, slightly different conditioning) but works anywhere.
    """
    joined = _join_prefix_steps(prefix_steps)
    user = (
        f"{problem}\n\n"
        "Solve this step by step. Think carefully, then give the final answer as "
        "\\boxed{answer} at the end.\n\n"
        "Here is the start of a reasoning chain. Continue it from exactly where "
        "it leaves off, then conclude with the final answer:\n\n"
        f"<think>\n{joined}\n\n"
    )
    return [{"role": "user", "content": user}]


# ----------------------------------------------------------------------------
# Rollout
# ----------------------------------------------------------------------------


@dataclass
class StepMCLabel:
    """One (trajectory, step) MC label row."""

    problem_id: str
    trajectory_id: int
    step_id: int  # 0-indexed; label scores "state AFTER step_id"
    mc_label: float
    mc_k: int
    mc_correct_count: int
    gold_answer: str
    prefix_n_steps: int
    rollout_model: str
    rollout_temperature: float
    mc_version: str = MC_VERSION
    ts_unix: float = field(default_factory=time.time)
    # Diagnostic: how many continuations we could actually parse into any answer.
    mc_answered_count: int = 0


@retry(
    retry=retry_if_exception_type(_RETRYABLE_EXC),
    wait=wait_exponential(multiplier=2, min=5, max=300),
    stop=stop_after_attempt(8),
    reraise=True,
)
async def _sample_continuations(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict],
    k: int,
    temperature: float,
    max_tokens: int,
    continue_final_message: bool,
) -> list[str]:
    """Request K sampled continuations in one call (vLLM handles parallel sampling).

    When `continue_final_message=True`, the extra-body flag tells vLLM to NOT
    add an assistant generation prompt — just continue the last assistant
    message as-is. Standard OpenAI clients accept `extra_body` and forward it.
    """
    extra: dict = {}
    if continue_final_message:
        extra = {"continue_final_message": True, "add_generation_prompt": False}

    resp = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        n=k,
        extra_body=extra if extra else None,
    )
    return [(c.message.content or "") for c in resp.choices]


async def rollout_from_prefix(
    client: AsyncOpenAI,
    model: str,
    problem: str,
    prefix_steps: list[str],
    k: int = 4,
    temperature: float = 0.8,
    max_tokens: int = 2048,
) -> tuple[list[str], bool]:
    """Sample K continuations from a (problem, prefix) pair.

    Returns (continuations, used_continue_flag). Tries the prefix-cache-friendly
    `continue_final_message` path first; on BadRequestError (older vLLM, or
    the flag is unsupported) falls back to the user-message-embedded form.
    """
    msgs = build_prefix_chat(problem, prefix_steps)
    try:
        outs = await _sample_continuations(
            client, model, msgs, k, temperature, max_tokens,
            continue_final_message=True,
        )
        return outs, True
    except BadRequestError:
        # vLLM version doesn't support the flag; use fallback form.
        msgs2 = build_prefix_fallback_chat(problem, prefix_steps)
        outs = await _sample_continuations(
            client, model, msgs2, k, temperature, max_tokens,
            continue_final_message=False,
        )
        return outs, False


def score_continuations(continuations: list[str], gold_answer: str) -> tuple[int, int]:
    """Return (n_correct, n_answered) across a batch of continuations.

    A continuation counts as "answered" if we parse any non-empty final answer,
    and "correct" if that answer matches `gold_answer`. Continuations with no
    parseable answer contribute 0 to the numerator AND to `n_answered` — they
    are effectively treated as wrong.
    """
    n_correct = 0
    n_answered = 0
    for c in continuations:
        ans = extract_final_answer(c)
        if ans:
            n_answered += 1
            if answers_match(ans, gold_answer):
                n_correct += 1
    return n_correct, n_answered


async def label_one_step(
    client: AsyncOpenAI,
    model: str,
    problem_id: str,
    trajectory_id: int,
    problem_text: str,
    steps: list[str],
    step_id: int,
    gold_answer: str,
    k: int = 4,
    temperature: float = 0.8,
    max_tokens: int = 2048,
) -> StepMCLabel:
    """Produce one MC step label: run K rollouts from prefix steps[0..step_id]
    and score them against the gold answer.

    `step_id` is 0-indexed and denotes "the state AFTER completing this step."
    So step_id=0 scores the prefix consisting of steps[:1]; step_id=n-1 scores
    the prefix of the full trajectory (mostly diagnostic — it should be
    ~1.0 for correct trajectories).
    """
    prefix = steps[: step_id + 1]
    continuations, _ = await rollout_from_prefix(
        client, model, problem_text, prefix,
        k=k, temperature=temperature, max_tokens=max_tokens,
    )
    n_correct, n_answered = score_continuations(continuations, gold_answer)

    return StepMCLabel(
        problem_id=problem_id,
        trajectory_id=trajectory_id,
        step_id=step_id,
        mc_label=n_correct / max(k, 1),
        mc_k=k,
        mc_correct_count=n_correct,
        mc_answered_count=n_answered,
        gold_answer=gold_answer,
        prefix_n_steps=len(prefix),
        rollout_model=model,
        rollout_temperature=temperature,
    )


async def label_trajectory(
    client: AsyncOpenAI,
    model: str,
    trajectory_row: dict,
    k: int = 4,
    temperature: float = 0.8,
    max_tokens: int = 2048,
    concurrency: int = 4,
    step_limit: Optional[int] = None,
) -> list[StepMCLabel]:
    """Label every step in one trajectory. Concurrency bounds per-trajectory
    fan-out so one trajectory can't hog the endpoint.

    `step_limit`: if set, only label the first N steps (useful for budget caps).
    """
    steps = list(trajectory_row["steps"])
    n_steps = len(steps)
    if step_limit is not None:
        n_steps = min(n_steps, step_limit)
    if n_steps == 0:
        return []

    sem = asyncio.Semaphore(concurrency)

    async def _one(step_id: int) -> Optional[StepMCLabel]:
        async with sem:
            try:
                return await label_one_step(
                    client, model,
                    problem_id=trajectory_row["problem_id"],
                    trajectory_id=int(trajectory_row["trajectory_id"]),
                    problem_text=trajectory_row["problem_text"],
                    steps=steps,
                    step_id=step_id,
                    gold_answer=trajectory_row["gold_answer"],
                    k=k, temperature=temperature, max_tokens=max_tokens,
                )
            except Exception as e:
                print(
                    f"[warn] MC rollout failed for "
                    f"{trajectory_row['problem_id']} traj={trajectory_row['trajectory_id']} "
                    f"step={step_id}: {type(e).__name__}: {e}"
                )
                return None

    results = await asyncio.gather(*(_one(i) for i in range(n_steps)))
    return [r for r in results if r is not None]


# ----------------------------------------------------------------------------
# Storage (parquet, resumable)
# ----------------------------------------------------------------------------


def _rows_from_labels(labels: list[StepMCLabel]) -> pd.DataFrame:
    return pd.DataFrame([l.__dict__ for l in labels])


def save_mc_labels(labels: list[StepMCLabel], path: Path) -> None:
    """Append-safe write. Dedup by (problem_id, trajectory_id, step_id, mc_version)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not labels:
        return
    new_df = _rows_from_labels(labels)
    if path.exists():
        old = pd.read_parquet(path)
        combined = pd.concat([old, new_df], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["problem_id", "trajectory_id", "step_id", "mc_version"],
            keep="last",
        )
        combined.to_parquet(path, index=False)
    else:
        new_df.to_parquet(path, index=False)


def load_mc_labels(path: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(path))


def completed_step_keys(path: Path, mc_version: str = MC_VERSION) -> set[tuple[str, int, int]]:
    """Return {(problem_id, trajectory_id, step_id)} already labeled at this version."""
    path = Path(path)
    if not path.exists():
        return set()
    df = pd.read_parquet(path)
    df = df[df["mc_version"] == mc_version]
    return {(r.problem_id, int(r.trajectory_id), int(r.step_id)) for r in df.itertuples()}
