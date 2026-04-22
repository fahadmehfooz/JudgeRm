"""Tests for judgerm.judges.

Mocks the AsyncOpenAI client so tests run offline, fast, deterministic.
No network calls, no judge models needed.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from judgerm.judges import (
    DEFAULT_ENSEMBLE,
    Judge,
    JudgeConfig,
    JudgeEnsemble,
    JudgeVerdict,
    _format_prior_steps,
    _parse_verdict,
)


# ---------------------------------------------------------------------------
# JudgeVerdict: score mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rating, expected_score",
    [(1, 0.0), (2, 0.25), (3, 0.5), (4, 0.75), (5, 1.0)],
)
def test_verdict_score_maps_1to5_onto_0to1(rating, expected_score):
    v = JudgeVerdict(rating=rating, rationale="ok")
    assert v.score == expected_score


@pytest.mark.parametrize("bad_rating", [0, 6, -1, 10])
def test_verdict_rejects_out_of_range(bad_rating):
    with pytest.raises(Exception):
        JudgeVerdict(rating=bad_rating, rationale="x")


# ---------------------------------------------------------------------------
# _parse_verdict: tolerant JSON extraction
# ---------------------------------------------------------------------------


def test_parse_clean_json():
    raw = '{"rating": 4, "rationale": "correct step"}'
    v = _parse_verdict(raw)
    assert v.rating == 4
    assert v.rationale == "correct step"


def test_parse_json_with_leading_prose():
    raw = 'Here is my judgment:\n{"rating": 3, "rationale": "partially right"}'
    v = _parse_verdict(raw)
    assert v.rating == 3


def test_parse_json_with_code_fences():
    raw = '```json\n{"rating": 5, "rationale": "perfect"}\n```'
    v = _parse_verdict(raw)
    assert v.rating == 5


def test_parse_json_with_trailing_text():
    raw = '{"rating": 2, "rationale": "wrong"}\nEnd of response.'
    v = _parse_verdict(raw)
    assert v.rating == 2


def test_parse_raises_on_no_json():
    with pytest.raises(ValueError):
        _parse_verdict("the step is wrong but no JSON here")


def test_parse_raises_on_malformed():
    with pytest.raises((ValueError, json.JSONDecodeError)):
        _parse_verdict("{bad json")


# ---------------------------------------------------------------------------
# _format_prior_steps
# ---------------------------------------------------------------------------


def test_format_empty_steps():
    assert _format_prior_steps([]) == "(none)"


def test_format_numbered_steps():
    result = _format_prior_steps(["subtract 2", "divide by 3"])
    assert "Step 1: subtract 2" in result
    assert "Step 2: divide by 3" in result


# ---------------------------------------------------------------------------
# Judge.judge_step — mocked upstream
# ---------------------------------------------------------------------------


def _make_chat_response(content: str) -> SimpleNamespace:
    """Shape matching openai.types.chat.ChatCompletion enough for our code."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


@pytest.mark.asyncio
async def test_judge_happy_path():
    cfg = JudgeConfig(name="qwen", model="Qwen/Qwen2.5-7B-Instruct")
    judge = Judge(cfg)

    fake_response = _make_chat_response(
        '{"rating": 4, "rationale": "correctly subtracts 2 from both sides"}'
    )

    with patch.object(judge._client.chat.completions, "create", new=AsyncMock(return_value=fake_response)):
        v = await judge.judge_step(
            problem="Solve 3x+2=11",
            prior_steps=[],
            current_step="Subtract 2 from both sides: 3x=9",
        )

    assert v is not None
    assert v.rating == 4
    assert v.score == 0.75


@pytest.mark.asyncio
async def test_judge_uses_strict_retry_on_garbage():
    cfg = JudgeConfig(name="qwen", model="Qwen/Qwen2.5-7B-Instruct")
    judge = Judge(cfg)

    # First call returns garbage, second call returns valid JSON.
    responses = [
        _make_chat_response("I cannot comply with that request."),
        _make_chat_response('{"rating": 2, "rationale": "contains arithmetic error"}'),
    ]
    call_mock = AsyncMock(side_effect=responses)

    with patch.object(judge._client.chat.completions, "create", new=call_mock):
        v = await judge.judge_step(
            problem="p",
            prior_steps=[],
            current_step="wrong step",
        )

    assert v is not None
    assert v.rating == 2
    # Verify the retry fired with a stricter follow-up message
    assert call_mock.call_count == 2


@pytest.mark.asyncio
async def test_judge_returns_none_after_two_parse_failures():
    cfg = JudgeConfig(name="qwen", model="Qwen/Qwen2.5-7B-Instruct")
    judge = Judge(cfg)

    responses = [
        _make_chat_response("still not json"),
        _make_chat_response("also not json"),
    ]
    call_mock = AsyncMock(side_effect=responses)

    with patch.object(judge._client.chat.completions, "create", new=call_mock):
        v = await judge.judge_step("p", [], "step")

    assert v is None
    assert call_mock.call_count == 2


# ---------------------------------------------------------------------------
# JudgeEnsemble — aggregate stats
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ensemble_agrees_low_disagreement():
    ensemble = JudgeEnsemble()

    # Three judges, all rate 4.
    for judge in ensemble.judges:
        fake = _make_chat_response('{"rating": 4, "rationale": "ok"}')
        judge._client.chat.completions.create = AsyncMock(return_value=fake)

    v = await ensemble.judge_step("p", [], "step")

    assert v.mean == 0.75
    assert v.std == 0.0
    assert v.disagreement is False
    assert len(v.scores) == 3


@pytest.mark.asyncio
async def test_ensemble_disagrees():
    ensemble = JudgeEnsemble()

    # Judges rate 1, 3, 5 — max disagreement.
    ratings = [1, 3, 5]
    for judge, rating in zip(ensemble.judges, ratings):
        fake = _make_chat_response(
            f'{{"rating": {rating}, "rationale": "rate {rating}"}}'
        )
        judge._client.chat.completions.create = AsyncMock(return_value=fake)

    v = await ensemble.judge_step("p", [], "step")

    assert v.mean == 0.5  # (0 + 0.5 + 1) / 3
    assert v.std > 0.25
    assert v.disagreement is True


@pytest.mark.asyncio
async def test_ensemble_handles_one_judge_failing():
    ensemble = JudgeEnsemble()

    # Judge 1: valid, Judge 2: parse-fails twice, Judge 3: valid
    replies = [
        _make_chat_response('{"rating": 4, "rationale": "ok"}'),   # qwen
        _make_chat_response("not json"),                            # llama try 1
        _make_chat_response("still not"),                           # llama try 2 → None
        _make_chat_response('{"rating": 5, "rationale": "great"}'), # mistral
    ]
    replies_iter = iter(replies)

    for judge in ensemble.judges:
        async def fake_create(*args, **kwargs):
            return next(replies_iter)
        judge._client.chat.completions.create = fake_create

    v = await ensemble.judge_step("p", [], "step")

    assert v.per_judge["qwen"] is not None
    assert v.per_judge["llama"] is None
    assert v.per_judge["mistral"] is not None
    assert len(v.scores) == 2


# ---------------------------------------------------------------------------
# to_row flattening for parquet
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ensemble_to_row_schema():
    ensemble = JudgeEnsemble()

    for judge in ensemble.judges:
        fake = _make_chat_response('{"rating": 4, "rationale": "ok"}')
        judge._client.chat.completions.create = AsyncMock(return_value=fake)

    v = await ensemble.judge_step("p", [], "step")
    row = ensemble.to_row(problem_id="p1", trajectory_id="t0", step_id=3, v=v)

    assert row["problem_id"] == "p1"
    assert row["trajectory_id"] == "t0"
    assert row["step_id"] == 3
    assert row["mean_score"] == 0.75
    assert row["disagreement"] is False
    # Per-judge columns present for all three
    for name in ("qwen", "llama", "mistral"):
        assert f"{name}_rating" in row
        assert f"{name}_score" in row
        assert f"{name}_rationale" in row
    assert row["prompt_version"] == "v1"


# ---------------------------------------------------------------------------
# Sanity: DEFAULT_ENSEMBLE matches the three PLAN.md judges
# ---------------------------------------------------------------------------


def test_default_ensemble_has_three_models():
    names = {j.name for j in DEFAULT_ENSEMBLE}
    assert names == {"qwen", "llama", "mistral"}
