"""Feature extraction from (problem, prior_steps, step, judge_rating).

For the MVP we use hand-engineered features — fast to compute at inference,
no additional models loaded. Paper version can compare against transformer
embedding features in an ablation.

Feature contract: always returns a fixed-order numpy array in `FEATURE_NAMES`
order so training/inference stay in sync.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

FEATURE_NAMES = [
    "judge_rating",       # 1..5 from single judge (or mean across ensemble)
    "step_idx",           # 0-based position in trajectory
    "n_steps_so_far",     # count of prior steps (redundant with step_idx but differs when we think traj-level)
    "step_len_chars",     # character length
    "step_len_tokens",    # crude token count = word count
    "has_number",         # 1 if the step contains any digit
    "has_equation",       # 1 if the step has = or \boxed or \\frac etc.
    "position_fraction",  # step_idx / (approx total steps in trajectory)
]

_EQ_TOKENS = ("=", "\\boxed", "\\frac", "\\times", "\\div", "\\sqrt")


def step_features(
    step_text: str,
    step_idx: int,
    judge_rating: Optional[float],
    total_steps_hint: Optional[int] = None,
) -> np.ndarray:
    """Extract features for a single step. See FEATURE_NAMES for order.

    `judge_rating` may be None at inference-time *before* the judge runs — in
    that case we default to 3.0 (neutral) so the calibrator can still score it.
    `total_steps_hint` is the trajectory's total step count if known; at
    true-streaming inference it's unknown, so we estimate on-the-fly.
    """
    rating = 3.0 if judge_rating is None else float(judge_rating)
    n_chars = len(step_text)
    n_tokens = len(step_text.split())
    has_num = int(any(c.isdigit() for c in step_text))
    has_eq = int(any(tok in step_text for tok in _EQ_TOKENS))

    total = total_steps_hint or max(step_idx + 1, 15)  # sensible default
    pos_frac = min(1.0, (step_idx + 1) / max(total, 1))

    return np.array(
        [rating, step_idx, step_idx, n_chars, n_tokens, has_num, has_eq, pos_frac],
        dtype=np.float32,
    )


def trajectory_to_features(
    steps: list[str],
    judge_ratings: list[Optional[float]],
) -> np.ndarray:
    """Extract features for every step in a trajectory. Shape (n_steps, n_feats)."""
    assert len(steps) == len(judge_ratings), "steps/ratings length mismatch"
    n = len(steps)
    return np.stack([
        step_features(s, i, r, total_steps_hint=n)
        for i, (s, r) in enumerate(zip(steps, judge_ratings))
    ])
