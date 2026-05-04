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
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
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

# NotFoundError + InternalServerError added because Azure Container Apps can
# return 404/5xx for ~minutes during cold restarts and revision rollovers.
# Without this, a transient outage silently skipped ~7K problems in one run.
_RETRYABLE_EXC = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    NotFoundError,
    InternalServerError,
)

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
    # Backoff up to 5 min so a Container App cold-restart (3-5 min) is rideable.
    wait=wait_exponential(multiplier=2, min=5, max=300),
    # 8 attempts × max 5 min each = up to ~30 min before giving up. Long but
    # bounded; the alternative is silently dropping work.
    stop=stop_after_attempt(8),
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


async def generate_trajectories_streaming(
    client: AsyncOpenAI,
    model: str,
    problems: list[Problem],
    n_samples_per_problem: int = 3,
    concurrency: int = 8,
    on_complete: Optional[Callable[[Trajectory], None]] = None,
    skip_keys: Optional[set[tuple[str, int]]] = None,
    **gen_kwargs,
) -> list[Trajectory]:
    """Resume-friendly variant. Crucial for the 10K run: `on_complete(traj)`
    fires as each trajectory lands, so the script can flush to parquet every
    N completions and recover from crashes without re-spending GPU on work
    that was already done.

    `skip_keys` — set of (problem_id, trajectory_id) pairs to skip entirely
    (no HTTP call at all). Callers should pass `completed_ids(output_path)`
    so a crashed run resumes for free.
    """
    sem = asyncio.Semaphore(concurrency)
    skip = skip_keys or set()

    async def _one(p: Problem, tid: int) -> Optional[Trajectory]:
        if (p.problem_id, tid) in skip:
            return None
        async with sem:
            try:
                t = await generate_trajectory(
                    client, model, p, trajectory_id=tid, **gen_kwargs
                )
            except Exception as e:
                print(
                    f"[warn] failed {p.problem_id} trajectory {tid}: "
                    f"{type(e).__name__}: {e}"
                )
                return None
        if on_complete is not None:
            # Isolate callback faults — a bad flush shouldn't poison generation.
            try:
                on_complete(t)
            except Exception as e:
                print(f"[warn] on_complete failed for {t.problem_id}/{tid}: {e}")
        return t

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


def load_humaneval(n: Optional[int] = None, seed: int = 42) -> list[Problem]:
    """Load HumanEval (Chen et al. 2021) as Problem list.

    Gold answer per row is the `canonical_solution` + `test` concatenation —
    we can't do string-equality grading on code, so we store both and
    depend on the evaluator (judgerm.code_eval) to run the tests.

    Note: `gold_answer` here is a proxy; use `extra.test` at eval time.
    HumanEval has 164 problems in the "test" split (the only split).
    """
    from datasets import load_dataset

    ds = load_dataset("openai_humaneval", split="test")
    if n is not None and n < len(ds):
        ds = ds.shuffle(seed=seed).select(range(n))

    out: list[Problem] = []
    for i, row in enumerate(ds):
        task_id = row["task_id"]  # e.g. "HumanEval/0"
        prompt = row["prompt"].rstrip()
        tests = row["test"]
        canonical = row.get("canonical_solution", "")
        # problem_text: the function signature + docstring. Model fills body.
        # Gold answer: for string-match grading we set the canonical body;
        # real grading runs `tests` via the code evaluator.
        out.append(Problem(
            problem_id=f"humaneval-{task_id.replace('/', '-').lower()}-{i}",
            problem_text=(
                prompt
                + "\n\nComplete this function. Reason about the algorithm "
                "step by step, then emit ONLY the function body (no markdown "
                "fence) as your final answer."
            ),
            gold_answer=canonical.strip(),
            source="humaneval/test",
        ))
    return out


def load_mmlu_pro_math(n: Optional[int] = None, seed: int = 42,
                      split: str = "test") -> list[Problem]:
    """Load MMLU-Pro math subset (Wang et al. 2024).

    We use this as the Day-2 third benchmark when GPQA's license blocks
    automated download. MMLU-Pro is CC-BY-4.0 and unrestricted. We filter
    to the "math" category — ~1.3K problems, multiple-choice with a single
    lettered answer.

    gold_answer is the correct option letter (e.g. "C"). Match against the
    model's last uppercase letter in answer text as a fallback heuristic
    (extract_final_answer returns the raw answer; comparison is done at
    eval time).
    """
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split=split)
    ds = ds.filter(lambda r: str(r.get("category", "")).lower() == "math")

    if n is not None and n < len(ds):
        ds = ds.shuffle(seed=seed).select(range(n))

    out: list[Problem] = []
    for i, row in enumerate(ds):
        options = row.get("options") or []
        # Build a multiple-choice prompt: "A) ...  B) ..."
        opts_text = "\n".join(
            f"{chr(65 + j)}) {opt}" for j, opt in enumerate(options)
        )
        q = row.get("question", "").strip()
        prompt = (
            f"{q}\n\n{opts_text}\n\n"
            "Solve step by step. Then give the final answer as \\boxed{LETTER} "
            "where LETTER is one of A, B, C, ..."
        )
        # gold: the correct answer letter (answer_index 0→A, 1→B, ...)
        ai = row.get("answer_index")
        if ai is None and row.get("answer"):
            # Some versions store "answer": "A"
            ai = ord(str(row["answer"]).strip().upper()[0]) - 65
        gold_letter = chr(65 + int(ai)) if ai is not None else ""
        out.append(Problem(
            problem_id=f"mmlupro-math-{split}-{i}",
            problem_text=prompt,
            gold_answer=gold_letter,
            source=f"mmlu-pro-math/{split}",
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
