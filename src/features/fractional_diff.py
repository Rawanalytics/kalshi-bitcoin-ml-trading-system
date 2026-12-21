"""Fractional differentiation (AFML Ch5).

The problem: raw price series is non-stationary (mean drifts over time, std
changes). Standard fix is integer differentiation - take the first difference
or log-return - which makes the series stationary BUT destroys all memory of
the past. Stationary returns with no memory is suboptimal for ML features.

Fractional differentiation lets us choose a non-integer order `d` between 0
(no differencing, full memory, non-stationary) and 1 (full differencing,
no memory, stationary). At d ~ 0.3-0.5, we get a stationary series that
RETAINS LONG-RUN MEMORY - better feature input than simple log-returns.

Algorithm:
  1. Compute weights via recursion: w_0 = 1; w_k = w_{k-1} x -(d - k + 1) / k
  2. Truncate weights when |w_k| < threshold (typically 1e-5)
  3. Apply weights as a backward-convolution to the input series

This is the "Fixed-Width Window" variant (FFD) that AFML recommends because
it produces consistent stationarity properties across the series.

Reference: AFML Ch5.4-5.6, Lopez de Prado.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fractional_diff_weights(d: float, size: int) -> np.ndarray:
    """Compute the fractional diff weights for order d up to size lags.

    w[0] = 1
    w[k] = w[k-1] x -(d - k + 1) / k

    These can be applied as a convolution: y[t] = sum_k(w[k] * x[t - k])
    """
    if d < 0 or d >= 1:
        raise ValueError(f"d must be in [0, 1), got {d}")
    weights = np.zeros(size)
    weights[0] = 1.0
    for k in range(1, size):
        weights[k] = weights[k - 1] * -(d - k + 1) / k
    return weights


def fractional_diff_weights_threshold(d: float, threshold: float = 1e-5,
                                       max_size: int = 10_000) -> np.ndarray:
    """Compute weights with size determined by threshold (AFML's FFD)."""
    weights = [1.0]
    for k in range(1, max_size):
        next_w = weights[-1] * -(d - k + 1) / k
        if abs(next_w) < threshold:
            break
        weights.append(next_w)
    return np.array(weights)


def fractional_diff(
    series: pd.Series,
    d: float,
    threshold: float = 1e-5,
) -> pd.Series:
    """Apply fractional differentiation to a time series.

    Args:
        series: pandas Series indexed by time (or position)
        d: order of differentiation, in [0, 1). 0.3-0.5 is typical.
        threshold: drop weights smaller than this magnitude (controls window size)

    Returns:
        Series of same length, with first (window-1) values = NaN due to lookback.
    """
    weights = fractional_diff_weights_threshold(d, threshold=threshold)
    width = len(weights)
    arr = series.to_numpy(dtype=float)
    n = len(arr)

    out = np.full(n, np.nan)
    for t in range(width - 1, n):
        window = arr[t - width + 1:t + 1][::-1]  # reverse to align with weights
        if np.any(~np.isfinite(window)):
            continue
        out[t] = float(np.dot(weights, window))
    return pd.Series(out, index=series.index, name=f"{series.name}_fd{d:.2f}")


def find_min_d_for_stationarity(
    series: pd.Series,
    *,
    d_grid: np.ndarray | None = None,
    threshold: float = 1e-5,
    adf_p_target: float = 0.05,
) -> dict:
    """Find the smallest d that makes `fractional_diff(series, d)` stationary.

    Uses augmented Dickey-Fuller test. Returns dict with chosen d, ADF stat,
    and p-value.

    Useful for picking d empirically rather than guessing 0.3 or 0.5.
    """
    from statsmodels.tsa.stattools import adfuller

    if d_grid is None:
        d_grid = np.arange(0.0, 1.0, 0.1)

    results = []
    for d in d_grid:
        try:
            fd = fractional_diff(series, d=d, threshold=threshold).dropna()
            if len(fd) < 100:
                continue
            adf_stat, p_value, *_ = adfuller(fd, regression="c", autolag="AIC")
            results.append({"d": float(d), "adf_stat": float(adf_stat),
                            "p_value": float(p_value), "n_obs": len(fd)})
        except Exception:
            continue

    # Pick smallest d where p < target
    chosen = None
    for r in results:
        if r["p_value"] < adf_p_target:
            chosen = r
            break
    if chosen is None:
        chosen = results[-1] if results else None
    return {"chosen": chosen, "all_results": results}
