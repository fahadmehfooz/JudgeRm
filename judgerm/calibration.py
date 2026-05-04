"""Calibration — turn raw judge scores into well-calibrated probabilities.

For the MVP PRM we use a two-stage calibrator:
  1. Platt-style temperature scaling to squish extreme logits
  2. Isotonic regression to map judge signal → P(trajectory correct)

The reason we calibrate: a single 7B judge is positive-biased (smoke test showed
73% of judgments at rating 5). Raw ratings are useful but not *probabilities*.
After calibration, `calibrator.predict_proba(x)` returns a real probability
interpretable as "given a step judged X, probability the trajectory is correct."

Usage:
    from judgerm.calibration import Calibrator
    cal = Calibrator().fit(features_train, y_train)
    cal.save(Path("checkpoints/calibrator.joblib"))

    # Later / at inference:
    cal = Calibrator.load(Path("checkpoints/calibrator.joblib"))
    probs = cal.predict_proba(features_inference)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class CalibrationMetrics:
    """Calibration quality metrics, reported at eval time."""

    ece: float          # Expected Calibration Error (lower = better, <0.05 is good)
    brier: float        # Brier score (lower = better)
    auc: float          # Discrimination (not calibration); higher = better
    n: int


def _expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Standard ECE: bin predictions by predicted prob, compute |freq - mean_pred|."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi)
        if lo == bins[0]:
            mask = (probs >= lo) & (probs < hi)
        if hi == bins[-1]:
            mask = (probs >= lo) & (probs <= hi)
        if not mask.any():
            continue
        accuracy = y_true[mask].mean()
        avg_pred = probs[mask].mean()
        weight = mask.mean()
        ece += weight * abs(accuracy - avg_pred)
    return float(ece)


def _brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((probs - y_true) ** 2))


def _auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Binary AUROC via rank. Returns 0.5 if undefined."""
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y_true, probs))
    except Exception:
        return 0.5


class Calibrator:
    """Fit: LogisticRegression (for features → P) then IsotonicRegression on top
    of the LR's predicted probability → calibrated P.

    This is a pragmatic MVP. Paper version would compare Platt / temperature /
    isotonic in an ablation.
    """

    def __init__(self):
        self.lr: Optional[object] = None
        self.iso: Optional[object] = None
        self.feature_names: list[str] = []

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[list[str]] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "Calibrator":
        """Fit LR → then isotonic on LR's predicted probs.

        `sample_weight` (optional) is forwarded to LogisticRegression and
        IsotonicRegression. Used by hard-negative mining to up-weight high-
        disagreement steps; defaults to uniform weighting.
        """
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression

        self.lr = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.lr.fit(X, y, sample_weight=sample_weight)

        # Calibrate on the same fit set (in a real paper use a holdout; here,
        # the dataset is small and we care more about shape than pristine perf)
        raw_probs = self.lr.predict_proba(X)[:, 1]
        self.iso = IsotonicRegression(out_of_bounds="clip")
        self.iso.fit(raw_probs, y, sample_weight=sample_weight)

        self.feature_names = feature_names or [f"f{i}" for i in range(X.shape[1])]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return calibrated P(trajectory correct)."""
        if self.lr is None or self.iso is None:
            raise RuntimeError("Calibrator not fit yet")
        raw = self.lr.predict_proba(X)[:, 1]
        return self.iso.transform(raw)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> CalibrationMetrics:
        probs = self.predict_proba(X)
        return CalibrationMetrics(
            ece=_expected_calibration_error(y.astype(float), probs),
            brier=_brier(y.astype(float), probs),
            auc=_auc(y.astype(int), probs),
            n=len(y),
        )

    # --- persistence ---

    def save(self, path: Path) -> None:
        import joblib
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "lr": self.lr,
                "iso": self.iso,
                "feature_names": self.feature_names,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "Calibrator":
        import joblib
        d = joblib.load(path)
        obj = cls()
        obj.lr = d["lr"]
        obj.iso = d["iso"]
        obj.feature_names = d["feature_names"]
        return obj
