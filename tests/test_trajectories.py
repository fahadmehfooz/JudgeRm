"""Tests for judgerm.trajectories.

Mocks the vLLM endpoint; no real generation happens.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from judgerm.trajectories import (
    MAX_STEPS_PER_TRAJECTORY,
    Problem,
    Trajectory,
    completed_ids,
    extract_final_answer,
    extract_reasoning,
    generate_trajectories_streaming,
    generate_trajectory,
    load_trajectories,
    save_trajectories,
    segment_steps,
)


# ---------------------------------------------------------------------------
# extract_reasoning
# ---------------------------------------------------------------------------


def test_extract_reasoning_with_think_tags():
    raw = "<think>\nLet me think about this...\nStep 1.\n</think>\nThe answer is 42."
    assert "Step 1" in extract_reasoning(raw)
    assert "The answer is 42" not in extract_reasoning(raw)


def test_extract_reasoning_without_think_tags():
    raw = "First compute A.\n\nThen compute B.\n\nFinal: 5."
    # Absent tags → full text is the reasoning
    assert extract_reasoning(raw) == raw.strip()


def test_extract_reasoning_multiline():
    raw = """<think>
Line 1

Line 2

Line 3
</think>
ans"""
    reasoning = extract_reasoning(raw)
    assert "Line 1" in reasoning and "Line 3" in reasoning


# ---------------------------------------------------------------------------
# extract_final_answer
# ---------------------------------------------------------------------------


def test_extract_boxed_answer():
    raw = "<think>stuff</think>\nTherefore \\boxed{42}."
    assert extract_final_answer(raw) == "42"


def test_extract_gsm8k_hash_answer():
    raw = "Solution:\n3 + 5 = 8\n#### 8"
    assert extract_final_answer(raw) == "8"


def test_extract_last_number_fallback():
    raw = "<think>thinking</think>\nSo the total is 127 after computing."
    assert extract_final_answer(raw) == "127"


def test_extract_empty_when_no_number():
    raw = "<think>hmm</think>\nI'm not sure."
    assert extract_final_answer(raw) == ""


def test_extract_prefers_boxed_over_tail():
    raw = "<think>stuff</think>\nAfter some steps \\boxed{99} and then later 100 appears."
    assert extract_final_answer(raw) == "99"


# ---------------------------------------------------------------------------
# segment_steps
# ---------------------------------------------------------------------------


def test_segment_double_newline():
    reasoning = "Step one is to add 2.\n\nStep two is to multiply.\n\nStep three we verify."
    steps = segment_steps(reasoning)
    assert len(steps) == 3
    assert "add 2" in steps[0]


def test_segment_filters_tiny_fragments():
    reasoning = "Valid step content here.\n\nOK.\n\nAnother substantive step."
    steps = segment_steps(reasoning)
    # "OK." should be filtered (< MIN_STEP_CHARS)
    assert len(steps) == 2


def test_segment_respects_cap():
    many = "\n\n".join([f"Step {i}: do something substantive" for i in range(100)])
    steps = segment_steps(many)
    assert len(steps) == MAX_STEPS_PER_TRAJECTORY


def test_segment_empty():
    assert segment_steps("") == []
    assert segment_steps("   \n\n   ") == []


# ---------------------------------------------------------------------------
# generate_trajectory — mocked upstream
# ---------------------------------------------------------------------------


def _mock_chat_resp(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


@pytest.mark.asyncio
async def test_generate_trajectory_end_to_end():
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

    raw_output = (
        "<think>\n"
        "First, subtract 2 from both sides to isolate 3x: 3x = 9.\n\n"
        "Then divide both sides by 3 to get x alone: x = 3.\n\n"
        "Verify: 3*3 + 2 = 11. Correct.\n"
        "</think>\n"
        "The answer is \\boxed{3}."
    )

    with patch.object(
        client.chat.completions, "create", new=AsyncMock(return_value=_mock_chat_resp(raw_output))
    ):
        problem = Problem(
            problem_id="test-0",
            problem_text="Solve 3x + 2 = 11",
            gold_answer="3",
            source="unit-test",
        )
        traj = await generate_trajectory(client, "test-model", problem, trajectory_id=0)

    assert traj.problem_id == "test-0"
    assert traj.trajectory_id == 0
    assert traj.final_answer == "3"
    assert traj.n_steps == 3
    assert "subtract 2" in traj.steps[0]
    assert traj.generation_model == "test-model"


@pytest.mark.asyncio
async def test_generate_trajectory_no_think_tags():
    """Model output without <think> tags should still segment sensibly."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

    raw_output = (
        "Step A: compute something useful.\n\n"
        "Step B: compute the next thing.\n\n"
        "Answer: 7"
    )

    with patch.object(
        client.chat.completions, "create", new=AsyncMock(return_value=_mock_chat_resp(raw_output))
    ):
        problem = Problem(problem_id="p1", problem_text="q", gold_answer="7", source="x")
        traj = await generate_trajectory(client, "m", problem)

    # Final answer extractor should pick up the last number
    assert traj.final_answer == "7"
    assert traj.n_steps >= 2


# ---------------------------------------------------------------------------
# save / load / completed_ids round-trip
# ---------------------------------------------------------------------------


def _sample_traj(pid: str, tid: int) -> Trajectory:
    return Trajectory(
        problem_id=pid,
        trajectory_id=tid,
        problem_text="q",
        gold_answer="1",
        raw_output="raw",
        reasoning="reasoning",
        final_answer="1",
        steps=["step a", "step b"],
        generation_model="test-model",
        source="unit",
    )


def test_save_load_roundtrip(tmp_path: Path):
    path = tmp_path / "out.parquet"
    trajs = [_sample_traj("p1", 0), _sample_traj("p1", 1), _sample_traj("p2", 0)]

    save_trajectories(trajs, path)
    df = load_trajectories(path)

    assert len(df) == 3
    assert set(df["problem_id"]) == {"p1", "p2"}
    assert df.iloc[0]["n_steps" if "n_steps" in df.columns else "steps"] is not None


def test_save_dedups_by_id_pair(tmp_path: Path):
    path = tmp_path / "out.parquet"
    save_trajectories([_sample_traj("p1", 0)], path)
    # Second save with the SAME (problem_id, trajectory_id) should overwrite
    save_trajectories([_sample_traj("p1", 0)], path)
    df = load_trajectories(path)
    assert len(df) == 1


def test_completed_ids(tmp_path: Path):
    path = tmp_path / "out.parquet"
    assert completed_ids(path) == set()

    save_trajectories(
        [_sample_traj("p1", 0), _sample_traj("p1", 1), _sample_traj("p2", 0)], path
    )
    ids = completed_ids(path)
    assert ids == {("p1", 0), ("p1", 1), ("p2", 0)}


# ---------------------------------------------------------------------------
# generate_trajectories_streaming
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_streaming_fires_on_complete_and_honors_skip_keys():
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
    raw = "<think>\nAdd 1+1.\n\nResult is 2.\n</think>\n\\boxed{2}"

    problems = [
        Problem(problem_id="p1", problem_text="q", gold_answer="2", source="x"),
        Problem(problem_id="p2", problem_text="q", gold_answer="2", source="x"),
    ]
    skip = {("p1", 0)}  # pretend p1/tid=0 already done; should be skipped entirely

    seen_keys: list[tuple[str, int]] = []

    def _on_complete(t: Trajectory) -> None:
        seen_keys.append((t.problem_id, t.trajectory_id))

    with patch.object(
        client.chat.completions, "create",
        new=AsyncMock(return_value=_mock_chat_resp(raw)),
    ) as mock_create:
        results = await generate_trajectories_streaming(
            client, "m", problems,
            n_samples_per_problem=2,
            concurrency=2,
            on_complete=_on_complete,
            skip_keys=skip,
        )

    # 4 total tasks, 1 skipped → 3 results, 3 callbacks, 3 HTTP calls.
    assert len(results) == 3
    assert len(seen_keys) == 3
    assert ("p1", 0) not in seen_keys
    assert mock_create.await_count == 3


@pytest.mark.asyncio
async def test_streaming_callback_error_does_not_poison_batch():
    """A bad on_complete must not kill the whole run."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
    raw = "<think>\nDo math.\n\nDone.\n</think>\n\\boxed{7}"

    problems = [Problem(problem_id=f"p{i}", problem_text="q",
                        gold_answer="7", source="x") for i in range(3)]

    call_count = {"n": 0}

    def _bad_callback(t: Trajectory) -> None:
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise RuntimeError("boom")

    with patch.object(
        client.chat.completions, "create",
        new=AsyncMock(return_value=_mock_chat_resp(raw)),
    ):
        results = await generate_trajectories_streaming(
            client, "m", problems,
            n_samples_per_problem=1, concurrency=1,
            on_complete=_bad_callback,
        )

    assert len(results) == 3  # all three generated despite one callback blowup
    assert call_count["n"] == 3  # callback fired for each
