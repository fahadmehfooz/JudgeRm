"""Adaptive-budget controller — decides when a reasoning trajectory is
"good enough" to stop and return the answer.

Two modes:

  1. **Post-hoc analysis** (`retrospective_stop`): given a full trajectory and
     its judge scores, find the earliest step where the calibrator's
     P(correct) ≥ τ AND answer prediction is stable across the next K steps.
     Used for offline analysis — "we would have saved X tokens."

  2. **Online step-by-step** (`OnlineController`): accumulates judge ratings
     as steps arrive and decides in real time whether to stop.

For the live MVP (`/v1/reason`), we use mode 1: generate the full trajectory,
then retrospectively compute "optimal stop" and report tokens saved vs full
budget. True streaming early-stop (mode 2 integrated with vLLM's generation)
is the paper's deployment section — future work.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from judgerm.calibration import Calibrator
from judgerm.features import trajectory_to_features


@dataclass
class ControllerDecision:
    """One controller verdict for a trajectory."""

    stopped_at_step: int            # 1-indexed step count where we'd stop (N means "ran to end")
    total_steps: int                # how many steps the full trajectory has
    confidence_at_stop: float       # calibrated P(correct) at stop point
    stable_prediction: bool         # whether answer was stable
    tokens_before_stop: int         # char count up to stop (proxy for tokens)
    tokens_full: int                # char count if we never stopped
    tokens_saved_ratio: float       # (full - before) / full
    threshold: float                # τ used


def retrospective_stop(
    calibrator: Calibrator,
    steps: list[str],
    judge_ratings: list[Optional[float]],
    threshold: float = 0.8,
    stability_window: int = 2,
) -> ControllerDecision:
    """Retrospective: given the full trajectory + ratings, return the earliest
    step where:
      (a) calibrated P(trajectory correct | step seen so far) >= threshold, AND
      (b) predicted answer is stable in the next `stability_window` steps.

    Since we don't re-extract final_answer at every step (expensive), we use
    a simpler heuristic: "answer stable" = the last `stability_window` steps
    all have calibrated P >= threshold. This is a pragmatic MVP — paper would
    implement real answer-extraction per step.
    """
    n = len(steps)
    if n == 0:
        return ControllerDecision(
            stopped_at_step=0, total_steps=0, confidence_at_stop=0.0,
            stable_prediction=False, tokens_before_stop=0, tokens_full=0,
            tokens_saved_ratio=0.0, threshold=threshold,
        )

    feats = trajectory_to_features(steps, judge_ratings)
    probs = calibrator.predict_proba(feats)

    cum_chars = np.cumsum([len(s) for s in steps])
    total_chars = int(cum_chars[-1])

    stop_idx = n  # default: run to end
    for i in range(n):
        window_probs = probs[i : i + stability_window]
        if len(window_probs) < stability_window:
            continue  # not enough runway
        if (window_probs >= threshold).all():
            stop_idx = i + stability_window  # stop after the stable window
            break

    stop_idx = min(stop_idx, n)
    tokens_before = int(cum_chars[stop_idx - 1]) if stop_idx > 0 else 0
    saved = 1 - (tokens_before / total_chars) if total_chars > 0 else 0.0

    return ControllerDecision(
        stopped_at_step=stop_idx,
        total_steps=n,
        confidence_at_stop=float(probs[stop_idx - 1]) if stop_idx > 0 else 0.0,
        stable_prediction=(stop_idx < n),
        tokens_before_stop=tokens_before,
        tokens_full=total_chars,
        tokens_saved_ratio=float(saved),
        threshold=threshold,
    )


# ----------------------------------------------------------------------------
# Online controller (used by the live /v1/reason endpoint)
# ----------------------------------------------------------------------------


class OnlineController:
    """Accumulates (step, judge_rating) pairs one at a time and decides
    whether the trajectory should stop.

    Paper's true streaming version would hook into vLLM's generation loop.
    This class is the clean interface we'd call from there.
    """

    def __init__(self, calibrator: Calibrator, threshold: float = 0.8, stability_window: int = 2):
        self.cal = calibrator
        self.threshold = threshold
        self.stability = stability_window
        self._steps: list[str] = []
        self._ratings: list[Optional[float]] = []
        self._recent_high_conf = 0

    def observe(self, step_text: str, judge_rating: Optional[float]) -> bool:
        """Add a step + rating. Return True if we should stop."""
        self._steps.append(step_text)
        self._ratings.append(judge_rating)

        feats = trajectory_to_features(self._steps, self._ratings)
        probs = self.cal.predict_proba(feats)
        latest_p = float(probs[-1])

        if latest_p >= self.threshold:
            self._recent_high_conf += 1
        else:
            self._recent_high_conf = 0

        return self._recent_high_conf >= self.stability
