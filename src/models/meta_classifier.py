"""LightGBM meta-classifier with Platt + isotonic calibration.

Trained to predict P(primary signal is directionally correct) given the
feature vector at signal time. The output is a calibrated probability - we
compare it to a threshold to decide whether to take the primary's bet.

Calibration is critical because the strategy ultimately compares this number
to Kalshi's implied probability. A miscalibrated 0.7 that's actually 0.55
would be invisible bias in the edge calculation.

Approach:
    1. Train LightGBM on (X_train, y_train)
    2. Fit Platt and isotonic calibrators on a held-out (X_cal, y_cal)
    3. Pick the calibrator with lower Expected Calibration Error on a third
       (X_val, y_val) split.
    4. At inference: lightgbm.predict_proba -> calibrator -> calibrated p.

For now we keep the model + hyperparameters extremely conservative
(small leaves, strong regularization) to discourage overfitting on the
small initial dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


@dataclass
class MetaClassifierResult:
    """Diagnostic bundle returned by `MetaClassifier.fit`."""

    n_train: int
    n_cal: int
    n_val: int
    base_brier: float
    platt_brier: float
    isotonic_brier: float
    base_ece: float
    platt_ece: float
    isotonic_ece: float
    calibrator_chosen: Literal["base", "platt", "isotonic"]
    feature_importances: dict[str, float]


class MetaClassifier:
    """LightGBM + calibration wrapper.

    Usage:
        clf = MetaClassifier(feature_names=FeatureVector.column_names())
        result = clf.fit(X_train, y_train, X_cal, y_cal, X_val, y_val)
        p = clf.predict_proba(X_test)
    """

    def __init__(
        self,
        feature_names: list[str],
        *,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 15,
        min_child_samples: int = 30,
        reg_alpha: float = 0.1,
        reg_lambda: float = 0.1,
        random_state: int = 42,
    ):
        self.feature_names = feature_names
        self._lgbm = LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            verbose=-1,
            class_weight="balanced",
        )
        self._calibrator: object | None = None
        self._calibrator_kind: str = "base"

    # --- training -----------------------------------------------------------

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_cal: pd.DataFrame,
        y_cal: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> MetaClassifierResult:
        # 1. Train base model
        self._lgbm.fit(X_train[self.feature_names], y_train)

        # 2. Fit Platt and isotonic on calibration set
        cal_raw = self._lgbm.predict_proba(X_cal[self.feature_names])[:, 1]
        platt = LogisticRegression(C=1.0, solver="lbfgs")
        platt.fit(cal_raw.reshape(-1, 1), y_cal)
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(cal_raw, y_cal)

        # 3. Evaluate all three on val
        val_raw = self._lgbm.predict_proba(X_val[self.feature_names])[:, 1]
        val_platt = platt.predict_proba(val_raw.reshape(-1, 1))[:, 1]
        val_iso = iso.predict(val_raw)

        base_brier = float(np.mean((val_raw - y_val) ** 2))
        platt_brier = float(np.mean((val_platt - y_val) ** 2))
        iso_brier = float(np.mean((val_iso - y_val) ** 2))

        base_ece = _expected_calibration_error(val_raw, y_val)
        platt_ece = _expected_calibration_error(val_platt, y_val)
        iso_ece = _expected_calibration_error(val_iso, y_val)

        # 4. Pick the best by ECE
        eces = {"base": base_ece, "platt": platt_ece, "isotonic": iso_ece}
        chosen = min(eces, key=lambda k: eces[k])
        self._calibrator_kind = chosen
        if chosen == "platt":
            self._calibrator = platt
        elif chosen == "isotonic":
            self._calibrator = iso
        else:
            self._calibrator = None

        # 5. Feature importance
        importances = dict(
            zip(self.feature_names, self._lgbm.feature_importances_, strict=False)
        )
        # Normalize so they sum to 1
        total = sum(importances.values()) or 1.0
        importances = {k: float(v) / total for k, v in importances.items()}

        return MetaClassifierResult(
            n_train=len(X_train), n_cal=len(X_cal), n_val=len(X_val),
            base_brier=base_brier, platt_brier=platt_brier, isotonic_brier=iso_brier,
            base_ece=base_ece, platt_ece=platt_ece, isotonic_ece=iso_ece,
            calibrator_chosen=chosen,
            feature_importances=importances,
        )

    # --- inference ----------------------------------------------------------

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return calibrated P(label=1) for each row."""
        raw = self._lgbm.predict_proba(X[self.feature_names])[:, 1]
        if self._calibrator_kind == "platt":
            return self._calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
        if self._calibrator_kind == "isotonic":
            return self._calibrator.predict(raw)
        return raw


# --- calibration metric ----------------------------------------------------


def _expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10,
) -> float:
    """ECE: weighted average gap between predicted prob and empirical rate per bin."""
    if len(probs) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.digitize(probs, bins[1:-1])
    n = len(probs)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        if not mask.any():
            continue
        p_pred = float(probs[mask].mean())
        p_true = float(labels[mask].mean())
        ece += abs(p_pred - p_true) * (mask.sum() / n)
    return float(ece)
