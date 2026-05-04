"""Tests for serving/reason_stream_server.py — focused on the step-boundary
detection logic, since the full streaming pipeline requires a live vLLM."""

from __future__ import annotations

from serving.reason_stream_server import _split_completed_steps


def test_split_no_boundary_yet():
    completed, tail = _split_completed_steps("the model is still writing the first")
    assert completed == []
    assert tail == "the model is still writing the first"


def test_split_one_completed_step():
    text = "Step one is done.\n\nNow writing step two..."
    completed, tail = _split_completed_steps(text)
    assert len(completed) == 1
    assert "Step one" in completed[0]
    assert tail == "Now writing step two..."


def test_split_two_completed_steps():
    text = (
        "Compute the sum: 3 + 5 = 8.\n\n"
        "Now multiply: 8 * 2 = 16.\n\n"
        "About to start step three..."
    )
    completed, tail = _split_completed_steps(text)
    assert len(completed) == 2
    assert "8 * 2" in completed[1]
    assert tail.startswith("About to start step three")


def test_split_filters_tiny_fragments():
    """`segment_steps` filters chunks under MIN_STEP_CHARS — match that."""
    text = "valid first step here\n\nOK\n\nanother substantive step\n\ntail"
    completed, tail = _split_completed_steps(text)
    # "OK" should be dropped; "tail" is in-progress.
    assert len(completed) == 2
    assert tail == "tail"
