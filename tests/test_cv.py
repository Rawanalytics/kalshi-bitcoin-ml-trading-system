"""Verify purged k-fold CV correctly purges overlapping training samples."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.cv import purged_kfold_splits


def test_kfold_yields_disjoint_test_sets() -> None:
    times = pd.Series(pd.date_range("2026-01-01", periods=100, freq="1min"))
    folds = list(purged_kfold_splits(times, n_folds=5,
                                     horizon=pd.Timedelta(minutes=15)))
    assert len(folds) == 5

    all_test = np.concatenate([f.test_idx for f in folds])
    assert len(all_test) == len(np.unique(all_test))
    assert set(all_test) == set(range(100))


def test_purging_drops_overlapping_train_samples() -> None:
    times = pd.Series(pd.date_range("2026-01-01", periods=100, freq="1min"))
    folds = list(purged_kfold_splits(
        times, n_folds=5,
        horizon=pd.Timedelta(minutes=15),
        embargo=pd.Timedelta(minutes=5),
    ))

    # For each fold, no train index's label horizon should land inside
    # the test window (with embargo).
    for fold in folds:
        train_times = times.iloc[fold.train_idx]
        # train sample t labels price at t + 15min; that label must NOT
        # fall inside [test_start - embargo, test_end + embargo].
        purge_start = fold.test_start - pd.Timedelta(minutes=5)
        purge_end = fold.test_end + pd.Timedelta(minutes=5)
        label_times = train_times + pd.Timedelta(minutes=15)
        leaked = ((label_times >= purge_start) & (label_times <= purge_end)).sum()
        # Some train samples sit fully after the test window, their label is
        # way outside; some sit fully before, label is also outside. Purging
        # should remove the overlapping middle band.
        assert leaked == 0, f"Leaked {leaked} samples into test fold"


def test_train_and_test_disjoint() -> None:
    times = pd.Series(pd.date_range("2026-01-01", periods=50, freq="2min"))
    for fold in purged_kfold_splits(times, n_folds=5,
                                    horizon=pd.Timedelta(minutes=10)):
        assert len(np.intersect1d(fold.train_idx, fold.test_idx)) == 0
