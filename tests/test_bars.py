"""Verify dollar-bar construction on a synthetic tick stream."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.bars import dollar_bars


def make_ticks(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-01", periods=n, freq="100ms")
    price = 50000 + rng.normal(0, 50, size=n).cumsum()
    size = np.abs(rng.normal(0.01, 0.005, size=n)) + 0.001
    side = rng.choice([-1, 1], size=n)
    return pd.DataFrame({"ts": ts, "price": price, "size": size, "side": side})


def test_dollar_bars_emit_when_threshold_reached() -> None:
    ticks = make_ticks(1000)
    threshold = 50_000  # USD per bar
    bars = dollar_bars(ticks, threshold)

    # Each bar's dollar volume should be >= threshold
    assert (bars["dollar_volume"] >= threshold).all()

    # The last bar might be partial / short -- but every emitted bar exceeds threshold
    # because we only emit AFTER crossing it.

    # Bars should be time-ordered and non-overlapping
    assert bars["open_ts"].is_monotonic_increasing
    assert bars["close_ts"].is_monotonic_increasing


def test_dollar_bars_preserve_price_extremes() -> None:
    ticks = make_ticks(500)
    bars = dollar_bars(ticks, 30_000)

    # For each bar, high >= max(open, close) and low <= min(open, close)
    assert (bars["high"] >= bars[["open", "close"]].max(axis=1)).all()
    assert (bars["low"] <= bars[["open", "close"]].min(axis=1)).all()


def test_dollar_bars_total_volume_conserved() -> None:
    ticks = make_ticks(500)
    threshold = 25_000
    bars = dollar_bars(ticks, threshold)

    # All but possibly the last partial accumulator are emitted; bar total dollars
    # should be <= total dollars in input (last partial dropped).
    total_in = (ticks["price"] * ticks["size"]).sum()
    total_out = bars["dollar_volume"].sum()
    assert total_out <= total_in
    # And we shouldn't have lost more than one threshold worth
    assert total_in - total_out < threshold
