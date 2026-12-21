"""Purged k-fold cross-validation for time-series labels (AFML Ch. 7).

Standard k-fold leaks future information when labels are computed over a
forward horizon: a training sample at time T predicts the price at T+H,
which means its label depends on data up to T+H. If a test sample falls
inside [T, T+H] we've leaked.

Purging removes training samples whose label horizon [t, t+H] overlaps
the test fold's time range. Embargo additionally drops training samples
just after the test set to prevent leakage via short-window autocorrelation.

This is the standard AFML treatment, simplified to assume a constant
forward horizon (which fits our 15-min Kalshi case).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FoldSpec:
    """One train/test split: arrays of sample indices."""

    train_idx: np.ndarray
    test_idx: np.ndarray
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def purged_kfold_splits(
    sample_times: pd.Series,
    n_folds: int = 5,
    horizon: pd.Timedelta = pd.Timedelta(minutes=15),
    embargo: pd.Timedelta = pd.Timedelta(minutes=5),
) -> Iterator[FoldSpec]:
    """Yield train/test splits where train samples whose [t, t+horizon]
    overlaps [test_start - embargo, test_end + embargo + horizon] are dropped.

    :param sample_times: pd.Series of sample timestamps (index doesn't matter).
    :param n_folds: number of contiguous-time folds.
    :param horizon: how far each label looks forward (e.g. 15 min for Kalshi).
    :param embargo: extra cushion on each side of the test fold.
    """
    if not sample_times.is_monotonic_increasing:
        sample_times = sample_times.sort_values().reset_index(drop=True)
    n = len(sample_times)
    if n < n_folds:
        return

    fold_boundaries = np.linspace(0, n, n_folds + 1, dtype=int)

    for k in range(n_folds):
        test_start_idx = fold_boundaries[k]
        test_end_idx = fold_boundaries[k + 1]
        test_idx = np.arange(test_start_idx, test_end_idx)
        if len(test_idx) == 0:
            continue

        test_start_t = sample_times.iloc[test_start_idx]
        test_end_t = sample_times.iloc[test_end_idx - 1]

        # Drop training samples whose label horizon overlaps the test window
        # +/- embargo. Specifically: a training sample at time t labels a
        # price at t+horizon; it must be true that
        #   either t + horizon < test_start_t - embargo
        #   or     t           > test_end_t   + embargo
        purge_start = test_start_t - embargo
        purge_end = test_end_t + embargo

        sample_label_end = sample_times + horizon
        keep_mask = (sample_label_end < purge_start) | (sample_times > purge_end)

        train_idx_all = np.arange(n)
        train_idx = train_idx_all[keep_mask.values & ~np.isin(train_idx_all, test_idx)]

        yield FoldSpec(
            train_idx=train_idx,
            test_idx=test_idx,
            test_start=test_start_t,
            test_end=test_end_t,
        )
