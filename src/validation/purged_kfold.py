"""Purged k-fold cross-validation with embargo (AFML Ch7).

Standard k-fold leaks information across folds when labels overlap in time.
For our Kalshi binaries, every Kalshi trade has a label = "did this contract
settle YES or NO" - meaning trades within the same contract share an outcome.
And contracts adjacent in time often have correlated outcomes (regime).

Purged k-fold addresses both:
  PURGE: when fold k is the test set, remove from training any sample whose
         LABEL HORIZON overlaps with test set timestamps. For us, label horizon
         = contract close. So if a training sample's contract closes during
         fold k's test window, we exclude it.

  EMBARGO: even purging isn't enough - features computed at time t are
         correlated with features at t+small_dt. Remove training samples
         that fall within `embargo_h` of the test boundaries.

This produces K independent validation results instead of 1. Lets us see if
"PnL across the strategy sweep" is robust across regimes or a single-window
fluke.

Reference: AFML Ch7, Lopez de Prado.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def purged_kfold_indices(
    signal_ts: pd.Series,
    label_close_ts: pd.Series,
    *,
    n_splits: int = 5,
    embargo_minutes: float = 60.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate (train_idx, test_idx) pairs for purged k-fold CV with embargo.

    Args:
        signal_ts: per-row timestamp when the decision is made (entry time)
        label_close_ts: per-row timestamp when the label is realized (contract close)
        n_splits: number of folds. 5 -> ~6 days each over 30 days.
        embargo_minutes: minutes of buffer between train and test boundaries.
            Should exceed the maximum label horizon (15 min for KXBTC15M).

    Returns:
        list of (train_indices, test_indices), one per fold. Indices are into
        the original signal_ts series.
    """
    n = len(signal_ts)
    if n != len(label_close_ts):
        raise ValueError("signal_ts and label_close_ts must have same length")

    # Convert to ns for fast comparisons
    sig_ns = pd.DatetimeIndex(pd.to_datetime(signal_ts, utc=True)).asi8
    close_ns = pd.DatetimeIndex(pd.to_datetime(label_close_ts, utc=True)).asi8

    # Sort by signal_ts so folds are time-contiguous
    order = np.argsort(sig_ns)
    sig_ns_sorted = sig_ns[order]
    close_ns_sorted = close_ns[order]

    fold_size = n // n_splits
    embargo_ns = int(embargo_minutes * 60 * 1_000_000_000)

    fold_index_pairs = []
    for k in range(n_splits):
        test_start = k * fold_size
        test_end = (k + 1) * fold_size if k < n_splits - 1 else n
        test_idx_sorted = np.arange(test_start, test_end)

        # Test set time bounds (in sorted order)
        test_t_start_ns = sig_ns_sorted[test_idx_sorted].min()
        test_t_end_ns = sig_ns_sorted[test_idx_sorted].max()

        # PURGE: drop training samples whose LABEL HORIZON intersects test window
        # i.e. close_ts is between (test_t_start - embargo) and (test_t_end + embargo)
        # OR signal_ts is between (test_t_start - embargo) and (test_t_end + embargo)
        purge_mask = (
            (close_ns_sorted >= test_t_start_ns - embargo_ns)
            & (close_ns_sorted <= test_t_end_ns + embargo_ns)
        ) | (
            (sig_ns_sorted >= test_t_start_ns - embargo_ns)
            & (sig_ns_sorted <= test_t_end_ns + embargo_ns)
        )

        # Training set: not in test, not purged
        train_mask = np.ones(n, dtype=bool)
        train_mask[test_idx_sorted] = False
        train_mask &= ~purge_mask

        # Translate back to original (unsorted) indices
        train_idx = order[np.where(train_mask)[0]]
        test_idx = order[test_idx_sorted]

        fold_index_pairs.append((train_idx, test_idx))

    return fold_index_pairs


def fold_summary_stats(
    fold_results: list[dict],
    metric_keys: tuple[str, ...] = ("avg_pnl", "total_pnl", "pct_pos_days"),
) -> dict:
    """Aggregate per-fold metrics into mean/std/min/max/n_positive_folds.

    Args:
        fold_results: list of dicts (one per fold), each containing the metric_keys
        metric_keys: which metrics to summarize

    Returns:
        Dict with keys like 'avg_pnl_mean', 'avg_pnl_std', 'avg_pnl_n_pos_folds', etc.
    """
    out = {}
    for key in metric_keys:
        vals = np.array([r.get(key, np.nan) for r in fold_results], dtype=float)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            out[f"{key}_mean"] = np.nan
            out[f"{key}_std"] = np.nan
            out[f"{key}_min"] = np.nan
            out[f"{key}_max"] = np.nan
            out[f"{key}_n_pos_folds"] = 0
            out[f"{key}_n_folds"] = 0
        else:
            out[f"{key}_mean"] = float(finite.mean())
            out[f"{key}_std"] = float(finite.std(ddof=1)) if finite.size > 1 else 0.0
            out[f"{key}_min"] = float(finite.min())
            out[f"{key}_max"] = float(finite.max())
            out[f"{key}_n_pos_folds"] = int((finite > 0).sum())
            out[f"{key}_n_folds"] = int(finite.size)
    return out


def deflated_sharpe(
    sharpe: float,
    n_observations: int,
    n_trials: int,
    skew: float = 0.0,
    excess_kurtosis: float = 0.0,
) -> float:
    """Deflated Sharpe Ratio (AFML Ch14) - corrects raw Sharpe for the multi-trial
    parameter-search bias and fat tails.

    Args:
        sharpe: raw observed Sharpe
        n_observations: number of returns observations (e.g., trading days)
        n_trials: number of strategy variants tested (= multiple-comparisons correction)
        skew: skewness of returns (default 0 = Gaussian)
        excess_kurtosis: excess kurtosis (default 0 = Gaussian)

    Returns:
        Probability that the observed Sharpe exceeds the threshold given
        random chance. > 0.5 = real-looking; < 0.5 = likely overfit.
    """
    from scipy.stats import norm

    # Threshold: Expected max Sharpe across n_trials random strategies
    # Approximation: E[max] ~ sqrt(2 ln N) with adjustments
    if n_trials < 1:
        n_trials = 1
    log_n_trials = np.log(n_trials) if n_trials > 1 else 1e-9
    threshold_sharpe = np.sqrt(
        (1 - np.euler_gamma) * norm.ppf(1 - 1 / n_trials)
        + np.euler_gamma * norm.ppf(1 - 1 / (n_trials * np.e))
    ) if n_trials > 1 else 0.0

    # Test statistic for observed > threshold
    numerator = (sharpe - threshold_sharpe) * np.sqrt(max(n_observations - 1, 1))
    variance_term = (
        1
        - skew * sharpe
        + ((excess_kurtosis - 1) / 4) * sharpe**2
    )
    if variance_term <= 0:
        variance_term = 1e-9
    denominator = np.sqrt(variance_term)
    z = numerator / denominator
    return float(norm.cdf(z))


def deflated_sharpe_from_pnl(
    pnls: np.ndarray,
    n_trials: int,
) -> dict:
    """Convenience: compute raw + deflated Sharpe directly from a PnL array.

    Returns dict: sharpe (raw), deflated_prob, n_obs, skew, kurt.
    """
    from scipy.stats import skew as scipy_skew, kurtosis as scipy_kurt

    pnls = np.asarray(pnls, dtype=float)
    if len(pnls) < 2:
        return {"sharpe": np.nan, "deflated_prob": np.nan,
                "n_obs": len(pnls), "skew": np.nan, "kurt": np.nan}
    mean = pnls.mean()
    std = pnls.std(ddof=1)
    if std == 0:
        sharpe = 0.0
    else:
        sharpe = mean / std * np.sqrt(252)  # annualized assuming daily-ish

    s = float(scipy_skew(pnls)) if len(pnls) > 2 else 0.0
    k = float(scipy_kurt(pnls)) if len(pnls) > 3 else 0.0

    return {
        "sharpe": float(sharpe),
        "deflated_prob": deflated_sharpe(sharpe, len(pnls), n_trials, s, k),
        "n_obs": len(pnls),
        "skew": s,
        "kurt": k,
    }
