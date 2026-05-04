"""Tests for judgerm/step_labels_mc.py.

All tests are offline — the HTTP layer is mocked via a fake AsyncOpenAI client.
This keeps `pytest` green without a warm Azure endpoint.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from judgerm.step_labels_mc import (
    MC_VERSION,
    answers_match,
    build_prefix_chat,
    build_prefix_fallback_chat,
    completed_step_keys,
    label_one_step,
    save_mc_labels,
    score_continuations,
    _normalize_answer,
)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_normalize_answer_strips_money_and_punctuation():
    assert _normalize_answer("$1,200.") == "1200"
    assert _normalize_answer(" 18  ") == "18"
    assert _normalize_answer("{42}") == "42"


def test_answers_match_numeric_fallback():
    # String equal after normalization.
    assert answers_match("1,200", "1200")
    # Numeric-equal though different formatting.
    assert answers_match("18.0", "18")
    # Non-match.
    assert not answers_match("18", "19")
    # Empty answers never match.
    assert not answers_match("", "18")
    assert not answers_match("18", "")


def test_build_prefix_chat_has_continue_friendly_shape():
    msgs = build_prefix_chat("What is 1+1?", ["First I'll add them.", "1 + 1 = 2."])
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"
    # Assistant prefix must open <think> and end with a blank line so the
    # model continues as a new step, not mid-sentence.
    assert msgs[1]["content"].startswith("<think>\n")
    assert msgs[1]["content"].endswith("\n\n")


def test_build_prefix_fallback_chat_is_single_user_turn():
    msgs = build_prefix_fallback_chat("Q?", ["step a", "step b"])
    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"
    assert "<think>" in msgs[0]["content"]
    assert "step a" in msgs[0]["content"]
    assert "step b" in msgs[0]["content"]


def test_score_continuations_counts_correct_and_answered():
    continuations = [
        "... so the answer is \\boxed{18}",
        "... therefore \\boxed{19}",
        "I can't figure this out.",       # no parseable answer
        "#### 18",                         # GSM8K-style
    ]
    n_correct, n_answered = score_continuations(continuations, gold_answer="18")
    assert n_answered == 3
    assert n_correct == 2


# ---------------------------------------------------------------------------
# label_one_step with a fake client
# ---------------------------------------------------------------------------


class _FakeChatCompletions:
    def __init__(self, replies: list[str]):
        self._replies = replies
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        # Build an OpenAI-SDK-shaped response with `choices[i].message.content`.
        choices = [
            SimpleNamespace(message=SimpleNamespace(content=r))
            for r in self._replies
        ]
        return SimpleNamespace(choices=choices)


class _FakeChat:
    def __init__(self, completions):
        self.completions = completions


class _FakeClient:
    def __init__(self, replies):
        self.chat = _FakeChat(_FakeChatCompletions(replies))


def test_label_one_step_fraction_correct():
    replies = [
        "reasoning... \\boxed{42}",   # correct
        "reasoning... \\boxed{42}",   # correct
        "reasoning... \\boxed{41}",   # wrong
        "gibberish",                  # unparseable → treated as wrong
    ]
    client = _FakeClient(replies)

    label = asyncio.run(label_one_step(
        client=client,  # type: ignore[arg-type]
        model="test/reasoning",
        problem_id="p1",
        trajectory_id=0,
        problem_text="Q?",
        steps=["step a", "step b", "step c"],
        step_id=1,
        gold_answer="42",
        k=4,
        temperature=0.8,
        max_tokens=128,
    ))
    assert label.mc_k == 4
    assert label.mc_correct_count == 2
    assert label.mc_answered_count == 3
    assert label.mc_label == 0.5
    assert label.prefix_n_steps == 2  # steps[:step_id+1] = first 2 steps
    assert label.mc_version == MC_VERSION


# ---------------------------------------------------------------------------
# Parquet roundtrip + dedup
# ---------------------------------------------------------------------------


def test_save_load_and_dedup(tmp_path: Path):
    from judgerm.step_labels_mc import StepMCLabel, load_mc_labels

    path = tmp_path / "mc.parquet"
    a = StepMCLabel(
        problem_id="p1", trajectory_id=0, step_id=0,
        mc_label=0.5, mc_k=4, mc_correct_count=2, mc_answered_count=4,
        gold_answer="42", prefix_n_steps=1,
        rollout_model="m", rollout_temperature=0.8,
    )
    b = StepMCLabel(
        problem_id="p1", trajectory_id=0, step_id=0,
        mc_label=0.75, mc_k=4, mc_correct_count=3, mc_answered_count=4,
        gold_answer="42", prefix_n_steps=1,
        rollout_model="m", rollout_temperature=0.8,
    )
    save_mc_labels([a], path)
    save_mc_labels([b], path)  # same key, should replace

    df = load_mc_labels(path)
    assert len(df) == 1
    assert df.iloc[0]["mc_label"] == 0.75  # keep=last

    keys = completed_step_keys(path)
    assert ("p1", 0, 0) in keys
