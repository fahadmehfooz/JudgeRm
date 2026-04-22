"""Live /v1/reason endpoint — the JudgeRM demo surface.

Given a problem, this server:
  1. Generates a full reasoning trajectory via vLLM
  2. Judges each step via vLLM (same endpoint, different model call)
  3. Runs the calibrated PRM + retrospective controller
  4. Returns the answer + per-step scores + stop-point decision

Run locally:
    export VLLM_BASE_URL="https://mlops-vllm.thankfulground-739a0387.eastus.azurecontainerapps.io/v1"
    export REASONING_MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"
    export JUDGE_MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"
    export CALIBRATOR_PATH="checkpoints/calibrator.joblib"
    uvicorn serving.reason_server:app --host 0.0.0.0 --port 8080

Then:
    curl -X POST http://localhost:8080/v1/reason \\
        -H "Content-Type: application/json" \\
        -d '{"problem": "If 3x + 2 = 11, what is x?"}'
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from judgerm.calibration import Calibrator
from judgerm.controller import retrospective_stop
from judgerm.judges import Judge, JudgeConfig
from judgerm.trajectories import (
    Problem,
    extract_final_answer,
    extract_reasoning,
    generate_trajectory,
    segment_steps,
)


# ----------------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------------


class ReasonRequest(BaseModel):
    problem: str = Field(min_length=1, max_length=2000)
    threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    stability_window: int = Field(default=2, ge=1, le=10)
    max_tokens: int = Field(default=4096, ge=128, le=16384)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class StepRecord(BaseModel):
    step_id: int
    text: str
    judge_rating: Optional[int]
    judge_rationale: Optional[str]
    calibrated_confidence: float


class ReasonResponse(BaseModel):
    # What the reasoning model produced
    final_answer: str
    raw_output: str
    # Per-step breakdown
    steps: list[StepRecord]
    # Controller verdict
    stopped_at_step: int
    total_steps: int
    tokens_saved_ratio: float
    confidence_at_stop: float
    stable_prediction: bool
    threshold_used: float
    # Timing
    generation_seconds: float
    judging_seconds: float
    total_seconds: float


# ----------------------------------------------------------------------------
# App state
# ----------------------------------------------------------------------------


class AppState:
    client: Optional[AsyncOpenAI] = None
    judge: Optional[Judge] = None
    calibrator: Optional[Calibrator] = None
    reasoning_model: str = ""
    judge_model: str = ""


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    vllm_url = os.environ.get("VLLM_BASE_URL")
    if not vllm_url:
        raise RuntimeError("VLLM_BASE_URL env var not set")

    reasoning_model = os.environ.get(
        "REASONING_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ"
    )
    judge_model = os.environ.get(
        "JUDGE_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ"
    )
    cal_path = os.environ.get("CALIBRATOR_PATH", "checkpoints/calibrator.joblib")

    state.client = AsyncOpenAI(base_url=vllm_url, api_key="EMPTY", timeout=300.0)
    state.judge = Judge(
        JudgeConfig(name="online", model=judge_model, base_url=vllm_url)
    )
    state.calibrator = Calibrator.load(cal_path)
    state.reasoning_model = reasoning_model
    state.judge_model = judge_model

    print(f"[JudgeRM] Reasoning model: {reasoning_model}")
    print(f"[JudgeRM] Judge model:     {judge_model}")
    print(f"[JudgeRM] Calibrator:      {cal_path}")
    print(f"[JudgeRM] vLLM endpoint:   {vllm_url}")

    try:
        yield
    finally:
        if state.client is not None:
            await state.client.close()


app = FastAPI(
    title="JudgeRM /v1/reason",
    description="Calibrated-PRM-guided adaptive reasoning.",
    version="0.1.0",
    lifespan=lifespan,
)


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "reasoning_model": state.reasoning_model,
        "judge_model": state.judge_model,
    }


@app.post("/v1/reason", response_model=ReasonResponse)
async def reason(req: ReasonRequest) -> ReasonResponse:
    if state.client is None or state.judge is None or state.calibrator is None:
        raise HTTPException(503, "server not initialised")

    total_t0 = time.perf_counter()

    # --- Step 1: generate full trajectory ---
    gen_t0 = time.perf_counter()
    problem = Problem(
        problem_id="live",
        problem_text=req.problem,
        gold_answer="",  # unknown at inference time
        source="online",
    )
    traj = await generate_trajectory(
        state.client,
        state.reasoning_model,
        problem,
        trajectory_id=0,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
    )
    gen_seconds = time.perf_counter() - gen_t0

    # --- Step 2: judge every step ---
    judge_t0 = time.perf_counter()
    judge_ratings: list[Optional[float]] = []
    rationales: list[Optional[str]] = []
    for step_id, step_text in enumerate(traj.steps):
        prior = traj.steps[:step_id]
        verdict = await state.judge.judge_step(
            problem=req.problem,
            prior_steps=prior,
            current_step=step_text,
        )
        if verdict is not None:
            judge_ratings.append(float(verdict.rating))
            rationales.append(verdict.rationale)
        else:
            judge_ratings.append(None)
            rationales.append(None)
    judge_seconds = time.perf_counter() - judge_t0

    # --- Step 3: controller decision ---
    decision = retrospective_stop(
        state.calibrator,
        traj.steps,
        judge_ratings,
        threshold=req.threshold,
        stability_window=req.stability_window,
    )

    # --- Step 4: compute per-step calibrated confidences for the response ---
    from judgerm.features import trajectory_to_features
    feats = trajectory_to_features(traj.steps, judge_ratings)
    confidences = state.calibrator.predict_proba(feats).tolist()

    step_records = [
        StepRecord(
            step_id=i,
            text=traj.steps[i],
            judge_rating=int(judge_ratings[i]) if judge_ratings[i] is not None else None,
            judge_rationale=rationales[i],
            calibrated_confidence=float(confidences[i]),
        )
        for i in range(len(traj.steps))
    ]

    total_seconds = time.perf_counter() - total_t0

    return ReasonResponse(
        final_answer=traj.final_answer,
        raw_output=traj.raw_output,
        steps=step_records,
        stopped_at_step=decision.stopped_at_step,
        total_steps=decision.total_steps,
        tokens_saved_ratio=decision.tokens_saved_ratio,
        confidence_at_stop=decision.confidence_at_stop,
        stable_prediction=decision.stable_prediction,
        threshold_used=decision.threshold,
        generation_seconds=gen_seconds,
        judging_seconds=judge_seconds,
        total_seconds=total_seconds,
    )
