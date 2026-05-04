"""Judge ensemble for step-level reasoning-quality scoring.

Phase R1 building block. See PLAN.md for the research framing.

Design (see session log for rationale):
  - Three self-hosted judges (Qwen2.5-7B, Llama-3.1-8B, Mistral-7B) served
    via vLLM's OpenAI-compatible endpoint. We swap the model behind a single
    endpoint by re-applying mlops-azure-demo's containerapp.yaml; the
    `JudgeConfig.model` string selects which model the endpoint should
    currently be serving.
  - Each call scores ONE step in context: (problem, prior_steps, current_step)
    -> {"rating": 1..5, "rationale": str}. Linearly mapped to [0, 1].
  - Ensemble returns per-judge scores + mean + std + disagreement flag.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError
from pydantic import BaseModel, Field, ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

DEFAULT_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
DEFAULT_API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")

DISAGREEMENT_STD_THRESHOLD = 0.25


# ---------------------------------------------------------------------------
# Prompt — research-critical. Keep this version-pinned; any change invalidates
# prior judge scores. If you edit, bump JUDGE_PROMPT_VERSION and re-run R1.
# ---------------------------------------------------------------------------

JUDGE_PROMPT_VERSION = "v1"

JUDGE_SYSTEM_PROMPT = """You are a rigorous grader of mathematical and scientific reasoning. \
You evaluate ONE step of a solution at a time, in the context of the problem and the steps taken so far. \
You reward steps that are mathematically/logically correct AND that make clear progress toward solving the problem. \
You penalize steps that are incorrect, circular, irrelevant, or that introduce errors.

You always respond with a single JSON object and nothing else."""

JUDGE_USER_TEMPLATE = """Problem:
{problem}

Reasoning so far (may be empty):
{prior_steps}

Current step to evaluate:
{current_step}

Rate the current step on a 1-5 scale:
  5 = correct and clearly advances the solution
  4 = correct and useful, minor redundancy or phrasing issues
  3 = partially correct or unclear, but not harmful
  2 = contains a small error or weak reasoning
  1 = incorrect, contradictory, or off-topic

Respond with ONLY a JSON object:
{{"rating": <int 1-5>, "rationale": "<one short sentence>"}}"""


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class JudgeVerdict(BaseModel):
    """Parsed output from a single judge call."""

    rating: int = Field(ge=1, le=5)
    rationale: str

    @property
    def score(self) -> float:
        """Rating mapped linearly to [0, 1]."""
        return (self.rating - 1) / 4.0


@dataclass(frozen=True)
class JudgeConfig:
    """One judge's identity + serving endpoint."""

    name: str  # short tag: "qwen", "llama", "mistral"
    model: str  # exact model string vLLM is serving, e.g. "Qwen/Qwen2.5-7B-Instruct"
    base_url: str = DEFAULT_BASE_URL
    api_key: str = DEFAULT_API_KEY
    temperature: float = 0.0
    max_tokens: int = 200
    # Mistral-Instruct v0.1-v0.3 chat templates reject a "system" role —
    # they require user/assistant alternation. Set this True to prepend the
    # system content into the user message instead.
    merge_system_into_user: bool = False


# Presets matching PLAN.md's three judges. The `model` string MUST match
# exactly what vLLM is currently serving (OpenAI-compat echoes it back).
# We keep each preset env-overridable so deployment-specific choices
# (e.g. AWQ vs bf16, community quant vs official) live in env, not code.
QWEN_JUDGE = JudgeConfig(
    name="qwen",
    model=os.environ.get("QWEN_JUDGE_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ"),
)
LLAMA_JUDGE = JudgeConfig(
    name="llama",
    model=os.environ.get("LLAMA_JUDGE_MODEL", "meta-llama/Llama-3.1-8B-Instruct"),
)
MISTRAL_JUDGE = JudgeConfig(
    name="mistral",
    model=os.environ.get("MISTRAL_JUDGE_MODEL", "mistralai/Mistral-7B-Instruct-v0.3"),
)

DEFAULT_ENSEMBLE: tuple[JudgeConfig, ...] = (QWEN_JUDGE, LLAMA_JUDGE, MISTRAL_JUDGE)


# ---------------------------------------------------------------------------
# Single-judge client
# ---------------------------------------------------------------------------


_RETRYABLE_EXC = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
)


# Cap prior-step context to keep judge prompts under 4096 tokens (the AWQ
# default max-model-len). Long-trajectory cases (>40 steps) used to overflow
# and silently lose ~5% of late-step judgments.
MAX_PRIOR_STEPS_IN_PROMPT = 12


def _format_prior_steps(prior_steps: list[str]) -> str:
    if not prior_steps:
        return "(none)"
    if len(prior_steps) <= MAX_PRIOR_STEPS_IN_PROMPT:
        return "\n".join(f"Step {i + 1}: {s}" for i, s in enumerate(prior_steps))
    # Keep the first 2 (problem framing) + the last K (recent context),
    # elide the middle so position numbers stay correct.
    head = prior_steps[:2]
    tail_start = len(prior_steps) - (MAX_PRIOR_STEPS_IN_PROMPT - 2)
    tail = prior_steps[tail_start:]
    parts = [f"Step {i + 1}: {s}" for i, s in enumerate(head)]
    parts.append(f"... ({tail_start - 2} earlier steps elided to fit context window) ...")
    parts.extend(f"Step {tail_start + i + 1}: {s}" for i, s in enumerate(tail))
    return "\n".join(parts)


def _parse_verdict(raw: str) -> JudgeVerdict:
    """Extract the first JSON object from the model's completion and validate it."""
    # Tolerate models that wrap JSON in prose or code fences.
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"no JSON object in judge response: {raw[:200]!r}")
    blob = raw[start : end + 1]
    obj = json.loads(blob)
    return JudgeVerdict.model_validate(obj)


class Judge:
    """Single-model judge backed by a vLLM OpenAI-compatible endpoint."""

    def __init__(self, config: JudgeConfig):
        self.config = config
        self._client = AsyncOpenAI(base_url=config.base_url, api_key=config.api_key)

    @retry(
        retry=retry_if_exception_type(_RETRYABLE_EXC),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=8),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def _complete(self, messages: list[dict[str, str]]) -> str:
        resp = await self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return resp.choices[0].message.content or ""

    async def judge_step(
        self,
        problem: str,
        prior_steps: list[str],
        current_step: str,
    ) -> JudgeVerdict | None:
        """Return a verdict for one reasoning step. None if parsing fails twice."""
        user_msg = JUDGE_USER_TEMPLATE.format(
            problem=problem.strip(),
            prior_steps=_format_prior_steps(prior_steps),
            current_step=current_step.strip(),
        )
        if self.config.merge_system_into_user:
            # Mistral-family models reject system roles; fold it into user.
            messages = [
                {"role": "user", "content": JUDGE_SYSTEM_PROMPT + "\n\n" + user_msg},
            ]
        else:
            messages = [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]

        raw = await self._complete(messages)
        try:
            return _parse_verdict(raw)
        except (ValueError, json.JSONDecodeError, ValidationError):
            pass

        # One retry with a stricter reminder appended.
        strict = messages + [
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": 'Your previous reply was not valid JSON. Reply with ONLY: {"rating": <int 1-5>, "rationale": "<short>"}',
            },
        ]
        raw2 = await self._complete(strict)
        try:
            return _parse_verdict(raw2)
        except (ValueError, json.JSONDecodeError, ValidationError):
            return None


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------


@dataclass
class EnsembleVerdict:
    """Aggregated output across the judge ensemble for a single step."""

    per_judge: dict[str, JudgeVerdict | None]  # name -> verdict (None if failed)
    scores: list[float] = field(default_factory=list)  # successful scores only
    mean: float | None = None
    std: float | None = None
    disagreement: bool = False
    prompt_version: str = JUDGE_PROMPT_VERSION


class JudgeEnsemble:
    """Runs the full judge ensemble concurrently and aggregates verdicts."""

    def __init__(self, configs: tuple[JudgeConfig, ...] = DEFAULT_ENSEMBLE):
        self.judges = [Judge(c) for c in configs]

    async def judge_step(
        self,
        problem: str,
        prior_steps: list[str],
        current_step: str,
    ) -> EnsembleVerdict:
        import asyncio
        import statistics

        results = await asyncio.gather(
            *(j.judge_step(problem, prior_steps, current_step) for j in self.judges),
            return_exceptions=False,
        )
        per_judge: dict[str, JudgeVerdict | None] = {
            j.config.name: r for j, r in zip(self.judges, results)
        }
        scores = [v.score for v in per_judge.values() if v is not None]

        if not scores:
            return EnsembleVerdict(per_judge=per_judge)

        mean = statistics.fmean(scores)
        std = statistics.pstdev(scores) if len(scores) > 1 else 0.0
        return EnsembleVerdict(
            per_judge=per_judge,
            scores=scores,
            mean=mean,
            std=std,
            disagreement=std > DISAGREEMENT_STD_THRESHOLD,
        )

    def to_row(self, problem_id: str, trajectory_id: str, step_id: int, v: EnsembleVerdict) -> dict[str, Any]:
        """Flatten an EnsembleVerdict into a parquet-friendly row."""
        row: dict[str, Any] = {
            "problem_id": problem_id,
            "trajectory_id": trajectory_id,
            "step_id": step_id,
            "prompt_version": v.prompt_version,
            "mean_score": v.mean,
            "std_score": v.std,
            "disagreement": v.disagreement,
        }
        for name, verdict in v.per_judge.items():
            row[f"{name}_rating"] = verdict.rating if verdict else None
            row[f"{name}_score"] = verdict.score if verdict else None
            row[f"{name}_rationale"] = verdict.rationale if verdict else None
        return row
