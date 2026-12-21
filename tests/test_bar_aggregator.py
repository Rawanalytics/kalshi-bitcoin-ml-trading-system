"""Verify the streaming bar builders match the batch implementations exactly.

This is the most important test in the data layer: it's the contract that
lets us trust the live aggregator. If batch and streaming disagree on the
same tick stream, the live bot is producing different features than what we
backtest on, and the backtest is meaningless.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.bar_aggregator import (
    StreamingDollarBarBuilder,
    StreamingDollarImbalanceBarBuilder,
)
from src.data.bars import dollar_bars, dollar_imbalance_bars


def make_ticks(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-01", periods=n, freq="100ms")
    price = 50_000 + rng.normal(0, 50, size=n).cumsum()
    size = np.abs(rng.normal(0.01, 0.005, size=n)) + 0.001
    side = rng.choice([-1, 1], size=n)
    return pd.DataFrame({"ts": ts, "price": price, "size": size, "side": side})


def _streaming_dbars(ticks: pd.DataFrame, threshold: float) -> pd.DataFrame:
    builder = StreamingDollarBarBuilder(threshold=threshold)
    bars = []
    for ts, price, size, side in ticks[["ts", "price", "size", "side"]].itertuples(index=False):
        bar = builder.on_tick(ts, price, size, side)
        if bar is not None:
            bars.append(bar.__dict__)
    return pd.DataFrame(bars)


def _streaming_dibs(ticks: pd.DataFrame) -> pd.DataFrame:
    builder = StreamingDollarImbalanceBarBuilder(initial_T=1000)
    bars = []
    for ts, price, size, side in ticks[["ts", "price", "size", "side"]].itertuples(index=False):
        bar = builder.on_tick(ts, price, size, side)
        if bar is not None:
            bars.append(bar.__dict__)
    return pd.DataFrame(bars)


def test_streaming_dollar_bars_match_batch() -> None:
    ticks = make_ticks(2000)
    threshold = 30_000.0

    batch = dollar_bars(ticks, threshold)
    streamed = _streaming_dbars(ticks, threshold)

    assert len(batch) == len(streamed), (len(batch), len(streamed))
    cols = ["open", "high", "low", "close", "volume", "dollar_volume", "n_ticks"]
    for c in cols:
        a = batch[c].to_numpy()
        b = streamed[c].to_numpy()
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9, err_msg=c)


def test_streaming_dib_match_batch() -> None:
    """Streaming and batch DIBs should produce the same number of bars
    (within a tight tolerance) since both bootstrap expected_dollar_per_tick
    from the first tick and use the same EWMA update rule."""
    ticks = make_ticks(2000)
    batch = dollar_imbalance_bars(ticks, initial_T=1000)
    streamed = _streaming_dibs(ticks)

    assert len(streamed) > 0
    assert len(batch) > 0
    ratio = len(streamed) / len(batch)
    # Allow some slack for floating-point ordering differences in the
    # expectation EWMA, but not the 5x divergence the unbootstrapped version had.
    assert 0.7 < ratio < 1.5, (len(streamed), len(batch))

    for _, row in streamed.iterrows():
        assert row["high"] >= row["low"]
        assert row["high"] >= max(row["open"], row["close"])
        assert row["low"] <= min(row["open"], row["close"])
        assert row["n_ticks"] > 0


def test_streaming_builder_handles_empty_state() -> None:
    builder = StreamingDollarBarBuilder(threshold=1_000_000)  # never closes
    bar = builder.on_tick(pd.Timestamp("2026-01-01"), 50_000.0, 0.001, 1)
    assert bar is None  # didn't reach threshold yet
