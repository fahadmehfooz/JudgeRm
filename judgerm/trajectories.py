"""Trajectory generation — sample reasoning chains from a reasoning LLM
(e.g. DeepSeek-R1-Distill-Qwen-7B) served via vLLM's OpenAI-compatible endpoint.

Pipeline: load problem → call model → parse `<think>...</think>` → segment into
steps → extract final answer → store as parquet.

Research notes (see PLAN.md):
  * Gold answers are stored for evaluation but **not** passed to judges.
    Judges see only (problem, prior_steps, current_step).
  * Step segmentation uses double-newline within `<think>` tags — R1-Distill's
    chain-of-thought is reliably newline-separated. If <think> tags are
    absent (some models), the full output is treated as reasoning.
  * Temperature 0.7 + sampling N trajectories per problem → diversity. The
    same problem produces N different trajectories; disagreement across them
    becomes a calibration signal.
  * Everything is resumable — re-running skips (problem_id, trajectory_id)
    pairs already in the output parquet.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

_RETRYABLE_EXC = (APIConnectionError, APITimeoutError, RateLimitError)

# Caps to keep runs bounded.
MAX_STEPS_PER_TRAJECTORY = 40
MIN_STEP_CHARS = 10         # skip single-token "steps" like "So."

# Endpoint / model defaults — override via env to match deployment.
# (Mirrors the pattern in judges.py so one endpoint can host reasoning + judges.)
DEFAULT_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
DEFAULT_API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")
DEFAULT_REASONING_MODEL = os.environ.get(
    "REASONING_MODEL", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
)

# Research-critical — pinned so downstream judge scores stay aligned with the
# exact prompt + segmentation logic that produced each trajectory. If you
# edit either, bump the version and re-generate (don't mix versions).
PROMPT_VERSION = "v1"
SEGMENTER_VERSION = "v1"

REASONING_USER_PROMPT = (
    "{problem}\n\n"
    "Solve this step by step. Think carefully, then give the final answer "
    "as \\boxed{{answer}} at the end."
)


# ----------------------------------------------------------------------------
# Data classes
# ----------------------------------------------------------------------------


@dataclass
class Problem:
    """One question from a benchmark dataset."""

    problem_id: str
    problem_text: str
    gold_answer: str
    source: str  # e.g. "gsm8k/train"


@dataclass
class Trajectory:
    """One sampled reasoning trajectory for a problem."""

    problem_id: str
    trajectory_id: int
    problem_text: str
    gold_answer: str
    raw_output: str
    reasoning: str            # content inside <think>...</think> (or raw if absent)
    final_answer: str         # extracted from raw_output
    steps: list[str] = field(default_factory=list)
    generation_model: str = ""
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: int = 4096
    source: str = ""
    prompt_version: str = PROMPT_VERSION
    segmenter_version: str = SEGMENTER_VERSION
    ts_unix: float = field(default_factory=time.time)

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    def to_row(self) -> dict:
        """Parquet-friendly flat dict. Steps stay as a list (parquet supports it)."""
        d = asdict(self)
        return d


# ----------------------------------------------------------------------------
# Parsing — research-critical
# ----------------------------------------------------------------------------


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_BOXED_RE = re.compile(r"\\boxed\s*\{([^}]+)\}")
_GSM_FINAL_RE = re.compile(r"####\s*([\-0-9.,/$]+)")
_LAST_NUMBER_RE = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)")


def extract_reasoning(raw: str) -> str:
    """Return content between <think> tags if present, else the full text."""
    m = _THINK_RE.search(raw)
    if m:
        return m.group(1).strip()
    return raw.strip()


def extract_final_answer(raw: str) -> str:
    """Extract the final answer. Order of preference:
      1. \\boxed{...}  (R1 / math-reasoning-model convention)
      2. #### <value>  (GSM8K convention)
      3. last number in the (post-</think>) tail
      4. empty string if none found
    """
    # \boxed{} first
    m = _BOXED_RE.search(raw)
    if m:
        return m.group(1).strip()

    # GSM8K #### marker
    m = _GSM_FINAL_RE.search(raw)
    if m:
        return m.group(1).strip().rstrip(".,")

    # Last number, preferably from the tail AFTER </think>
    tail = raw
    end_think = raw.rfind("</think>")
    if end_think != -1:
        tail = raw[end_think + len("</think>"):]
    nums = _LAST_NUMBER_RE.findall(tail)
    if nums:
        return nums[-1].strip().rstrip(".,")

    return ""


def segment_steps(reasoning: str, max_steps: int = MAX_STEPS_PER_TRAJECTORY) -> list[str]:
    """Split reasoning into discrete steps by double-newline boundaries.

    Filters out tiny fragments (<10 chars) and caps at max_steps to bound cost.
    """
    if not reasoning:
        return []
    # Normalise whitespace, then split on 2+ newlines.
    chunks = re.split(r"\n\s*\n+", reasoning.strip())
    steps = [c.strip() for c in chunks if len(c.strip()) >= MIN_STEP_CHARS]
    return steps[:max_steps]


# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------


@retry(
    retry=retry_if_exception_type(_RETRYABLE_EXC),
    wait=wait_exponential(multiplier=1, min=2, max=15),
    stop=stop_after_attempt(3),
    reraise=True,
)
async def _complete(
    client: AsyncOpenAI,
    model: str,
    problem_text: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> str:
    """Send one completion request. Retries on transient errors."""
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": REASONING_USER_PROMPT.format(problem=problem_text),
            }
        ],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


async def generate_trajectory(
    client: AsyncOpenAI,
    model: str,
    problem: Problem,
    trajectory_id: int = 0,
    temperature: float = 0.7,
    top_p: float = 1.0,
    max_tokens: int = 4096,
) -> Trajectory:
    """Sample one reasoning trajectory for a problem."""
    raw = await _complete(client, model, problem.problem_text, temperature, top_p, max_tokens)
    reasoning = extract_reasoning(raw)
    final = extract_final_answer(raw)
    steps = segment_steps(reasoning)

    return Trajectory(
        problem_id=problem.problem_id,
        trajectory_id=trajectory_id,
        problem_text=problem.problem_text,
        gold_answer=problem.gold_answer,
        raw_output=raw,
        reasoning=reasoning,
        final_answer=final,
        steps=steps,
        generation_model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        source=problem.source,
    )


async def generate_trajectories(
    client: AsyncOpenAI,
    model: str,
    problems: list[Problem],
    n_samples_per_problem: int = 3,
    concurrency: int = 8,
    **gen_kwargs,
) -> list[Trajectory]:
    """Sample multiple trajectories per problem with bounded concurrency.

    Concurrency=8 is a reasonable default for a single vLLM replica on a T4 —
    vLLM's continuous batching handles it comfortably. Bump higher on A100.
    """
    sem = asyncio.Semaphore(concurrency)

    async def _one(p: Problem, tid: int) -> Optional[Trajectory]:
        async with sem:
            try:
                return await generate_trajectory(
                    client, model, p, trajectory_id=tid, **gen_kwargs
                )
            except Exception as e:  # generation-side errors shouldn't kill the batch
                print(
                    f"[warn] failed {p.problem_id} trajectory {tid}: "
                    f"{type(e).__name__}: {e}"
                )
                return None

    tasks = [
        _one(p, tid)
        for p in problems
        for tid in range(n_samples_per_problem)
    ]
    results = await asyncio.gather(*tasks)
    return [r for r in results if r is not None]


# ----------------------------------------------------------------------------
# Dataset loading
# ----------------------------------------------------------------------------


def load_math(split: str = "train", n: Optional[int] = None, seed: int = 42) -> list[Problem]:
    """Load the MATH dataset (Hendrycks et al.) as Problem list.

    Uses `HuggingFaceH4/MATH-500` as a lightweight, 500-problem test slice that
    doesn't require the full competition_math download. Gold answer is the
    boxed result parsed from the solution.

    split: "test" is the MATH-500 style eval set. There is no "train" split in this slice.
    """
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split=split if split != "train" else "test")
    if n is not None and n < len(ds):
        ds = ds.shuffle(seed=seed).select(range(n))

    out: list[Problem] = []
    for i, row in enumerate(ds):
        q = row.get("problem", row.get("question", "")).strip()
        sol = row.get("solution", "").strip()
        # Gold answer: prefer "answer" field if present, else parse \boxed{} from solution.
        gold = row.get("answer")
        if not gold:
            m = _BOXED_RE.search(sol)
            gold = m.group(1).strip() if m else ""
        out.append(Problem(
            problem_id=f"math-{split}-{i}",
            problem_text=q,
            gold_answer=str(gold),
            source=f"math/{split}",
        ))
    return out


def load_gsm8k(split: str = "train", n: Optional[int] = None, seed: int = 42) -> list[Problem]:
    """Load GSM8K as a list of Problem. `split` in {train, test}.

    GSM8K rows look like:
      {"question": "...", "answer": "...\n#### 18"}
    We take the full answer string as gold and also expose the numeric final.
    """
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    if n is not None and n < len(ds):
        ds = ds.shuffle(seed=seed).select(range(n))

    out: list[Problem] = []
    for i, row in enumerate(ds):
        q = row["question"].strip()
        a = row["answer"].strip()
        m = _GSM_FINAL_RE.search(a)
        gold = m.group(1).strip().rstrip(".,") if m else a
        out.append(Problem(
            problem_id=f"gsm8k-{split}-{i}",
            problem_text=q,
            gold_answer=gold,
            source=f"gsm8k/{split}",
        ))
    return out


# ----------------------------------------------------------------------------
# Storage (parquet, resumable)
# ----------------------------------------------------------------------------


def save_trajectories(trajectories: list[Trajectory], path: Path) -> None:
    """Append-safe write. Creates dir if missing. Dedup by (problem_id, trajectory_id)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([t.to_row() for t in trajectories])
    if path.exists():
        old = pd.read_parquet(path)
        combined = pd.concat([old, new_df], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["problem_id", "trajectory_id"], keep="last"
        )
        combined.to_parquet(path, index=False)
    else:
        new_df.to_parquet(path, index=False)


def load_trajectories(path: Path) -> pd.DataFrame:
    """Load previously saved trajectories as a DataFrame."""
    return pd.read_parquet(Path(path))


def completed_ids(path: Path) -> set[tuple[str, int]]:
    """Return the set of already-generated (problem_id, trajectory_id) pairs."""
    path = Path(path)
    if not path.exists():
        return set()
    df = pd.read_parquet(path)
    return {(row.problem_id, row.trajectory_id) for row in df.itertuples()}
