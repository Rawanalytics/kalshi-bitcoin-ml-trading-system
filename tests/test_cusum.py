"""Verify the CUSUM filter triggers on threshold crossings."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.cusum import cusum_filter


def test_no_events_on_flat_series() -> None:
    prices = pd.Series(
        np.full(100, 100.0), index=pd.date_range("2026-01-01", periods=100, freq="1min")
    )
    events = cusum_filter(prices, h=0.01)
    assert len(events) == 0


def test_event_on_large_jump() -> None:
    # A 5% jump should trigger when h = 1%
    prices = pd.Series(
        [100.0] * 50 + [105.0] * 50,
        index=pd.date_range("2026-01-01", periods=100, freq="1min"),
    )
    events = cusum_filter(prices, h=0.01)
    assert len(events) >= 1


def test_resets_after_event() -> None:
    # Sequential 2% jumps separated by flat -- should fire each time
    prices_list = []
    base = 100.0
    for _ in range(5):
        prices_list.extend([base] * 5)
        base *= 1.02
    prices = pd.Series(prices_list, index=pd.date_range("2026-01-01", periods=len(prices_list), freq="1min"))
    events = cusum_filter(prices, h=0.01)
    assert len(events) >= 4  # Should fire on each jump after the first level


def test_negative_threshold_raises() -> None:
    import pytest
    prices = pd.Series([100.0, 101.0])
    with pytest.raises(ValueError):
        cusum_filter(prices, h=-0.01)
