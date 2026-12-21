"""Post-hoc probability calibration for v12 model.

Background: the v12 LightGBM model has high discrimination (AUC ~0.70) but
is miscalibrated - predicted probabilities don't match empirical rates. The
diagnose_predictions.py run on 2026-05-12 showed mean predicted P(NO) of
0.42 vs actual NO rate of 0.67 (25 percentage point under-prediction). On
the cloud paper trade, this shows up as the strategy emitting almost
exclusively YES bets (~98% YES, ~2% NO), where the earlier paper run had
pointed to a much more balanced mix.

This module provides Platt scaling: a sigmoid mapping from raw model output
to calibrated probabilities. Platt is the standard, well-behaved post-hoc
calibration for monotonically-miscalibrated classifiers. It learns two
parameters (A, B) and maps raw_prob -> sigmoid(A * raw_prob + B).

When NOT to use Platt:
- If the miscalibration is non-monotonic (e.g., model says 0.3 sometimes
  for true rate 0.5, other times for true rate 0.1). In that case isotonic
  regression is more flexible. We can add IsotonicCalibrator later if needed.
- If the model has low discrimination (AUC ~0.5). Calibration can't fix that.

Usage:
    from src.models.calibrator import PlattCalibrator

    # Fit on (raw_pred, actual_label) pairs
    cal = PlattCalibrator()
    cal.fit(raw_probs, actual_labels)
    cal.save("data/v12_calibrator.pkl")

    # At inference time
    cal = PlattCalibrator.load("data/v12_calibrator.pkl")
    raw = model.predict_proba(X)[:, 1]
    calibrated = cal.transform(raw)

The calibrator is pickle-portable and deterministic - same inputs always
produce same outputs. No external state.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass
class PlattCalibrator:
    """Sigmoid post-hoc calibration: P(class | raw) = sigmoid(A * raw + B).

    Two-parameter calibration (A is slope, B is intercept). Fit via
    logistic regression on (raw_prob, label) pairs. Equivalent to Platt
    scaling for classifier outputs.
    """

    A: float = 0.0
    B: float = 0.0
    fitted: bool = False
    n_train: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def fit(self, raw_probs: np.ndarray, labels: np.ndarray) -> "PlattCalibrator":
        """Fit the sigmoid mapping on (raw_prob, actual_label) pairs.

        Args:
            raw_probs: 1-D array of raw model probabilities in [0, 1].
            labels: 1-D array of binary outcomes (0 or 1), matched index-wise.

        Returns self (for fluent chaining).
        """
        raw = np.asarray(raw_probs, dtype=float)
        y = np.asarray(labels, dtype=int)

        if raw.shape != y.shape:
            raise ValueError(
                f"raw_probs and labels must match shape: {raw.shape} vs {y.shape}"
            )
        if not ((y == 0) | (y == 1)).all():
            raise ValueError("labels must be binary (0 or 1)")
        if (raw < 0).any() or (raw > 1).any():
            raise ValueError("raw_probs must be in [0, 1]")

        # Logistic regression with one feature = Platt scaling.
        # C=1e10 effectively disables regularization (we want the MLE fit).
        lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
        lr.fit(raw.reshape(-1, 1), y)

        self.A = float(lr.coef_[0, 0])
        self.B = float(lr.intercept_[0])
        self.fitted = True
        self.n_train = int(len(y))

        # Pre-compute diagnostic metadata for the saved artifact
        cal = self.transform(raw)
        self.metadata = {
            "n_train": self.n_train,
            "raw_mean": float(np.mean(raw)),
            "raw_std": float(np.std(raw)),
            "calibrated_mean": float(np.mean(cal)),
            "actual_mean": float(np.mean(y)),
            "raw_actual_gap": float(np.mean(raw) - np.mean(y)),
            "calibrated_actual_gap": float(np.mean(cal) - np.mean(y)),
        }
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        """Apply the calibration mapping. Returns calibrated probabilities."""
        if not self.fitted:
            raise RuntimeError("PlattCalibrator not fitted. Call .fit() first.")
        raw = np.asarray(raw_probs, dtype=float)
        z = self.A * raw + self.B
        # Numerically stable sigmoid
        return np.where(
            z >= 0,
            1.0 / (1.0 + np.exp(-z)),
            np.exp(z) / (1.0 + np.exp(z)),
        )

    def __call__(self, raw_probs: np.ndarray) -> np.ndarray:
        """Convenience: cal(raw) is equivalent to cal.transform(raw)."""
        return self.transform(raw_probs)

    def save(self, path: str | Path) -> None:
        """Pickle the calibrator to disk."""
        data = {
            "type": "PlattCalibrator",
            "version": 1,
            "A": self.A,
            "B": self.B,
            "fitted": self.fitted,
            "n_train": self.n_train,
            "metadata": self.metadata,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(data, f)

    @classmethod
    def load(cls, path: str | Path) -> "PlattCalibrator":
        """Load a fitted calibrator from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        if not isinstance(data, dict) or data.get("type") != "PlattCalibrator":
            raise ValueError(
                f"File at {path} is not a PlattCalibrator pickle "
                f"(got type={data.get('type') if isinstance(data, dict) else type(data).__name__})"
            )
        cal = cls(
            A=data["A"],
            B=data["B"],
            fitted=data["fitted"],
            n_train=data["n_train"],
            metadata=data.get("metadata", {}),
        )
        return cal

    def __repr__(self) -> str:
        if not self.fitted:
            return "PlattCalibrator(unfitted)"
        return (
            f"PlattCalibrator(A={self.A:.4f}, B={self.B:.4f}, "
            f"n_train={self.n_train}, "
            f"raw_mean={self.metadata.get('raw_mean', float('nan')):.4f} -> "
            f"calibrated_mean={self.metadata.get('calibrated_mean', float('nan')):.4f}, "
            f"actual_mean={self.metadata.get('actual_mean', float('nan')):.4f})"
        )
