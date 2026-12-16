"""Fractional differentiation (AFML Ch. 5).

Classical first-difference (returns) makes a series stationary but destroys
all long-memory of the level. Fractional differentiation finds the smallest
d in [0, 1] such that the differenced series passes ADF stationarity, while
retaining as much memory of the original level as possible.

We use the fixed-width window implementation from AFML (Ch. 5.5.2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


def _get_weights_ffd(d: float, threshold: float) -> np.ndarray:
    """Generate weights with the fixed-width window method (AFML Ch.5.5.2)."""
    w = [1.0]
    k = 1
    while True:
        next_w = -w[-1] * (d - k + 1) / k
        if abs(next_w) < threshold:
            break
        w.append(next_w)
        k += 1
    return np.array(w[::-1]).reshape(-1, 1)


def frac_diff_ffd(series: pd.Series, d: float, threshold: float = 1e-5) -> pd.Series:
    """Fractionally differentiate `series` with order `d` using fixed-width window.

    :param series: 1-D pd.Series indexed by time.
    :param d: order of differentiation in [0, 1]. d=0 is the original series, d=1 is returns.
    :param threshold: weight magnitude below which we drop tail terms (controls window size).
    :returns: pd.Series of length len(series) - len(weights) + 1.
    """
    weights = _get_weights_ffd(d, threshold)
    width = len(weights)
    out = np.full(len(series), np.nan)
    arr = series.values

    for i in range(width - 1, len(series)):
        out[i] = float(weights.T @ arr[i - width + 1 : i + 1])

    return pd.Series(out, index=series.index, name=f"{series.name}_fd{d:.2f}")


def find_min_d(
    series: pd.Series,
    *,
    d_grid: np.ndarray | None = None,
    p_value: float = 0.05,
    threshold: float = 1e-5,
) -> tuple[float, pd.Series]:
    """Sweep d in [0, 1] and return the minimum d such that ADF p-value < p_value.

    :returns: (best_d, the differentiated series at best_d).
    Raises ValueError if no d in the grid achieves stationarity.
    """
    if d_grid is None:
        d_grid = np.arange(0.0, 1.01, 0.05)

    for d in d_grid:
        diff = frac_diff_ffd(series, d, threshold=threshold).dropna()
        if len(diff) < 50:
            continue
        adf_p = adfuller(diff, autolag="AIC")[1]
        if adf_p < p_value:
            return float(d), diff

    raise ValueError(
        f"Could not find d in {d_grid[0]:.2f}..{d_grid[-1]:.2f} that makes the "
        f"series stationary at p<{p_value}."
    )
