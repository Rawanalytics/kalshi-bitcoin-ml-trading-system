"""Tick store roundtrip: write a batch of ticks, read them back, assert equal."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.data.coinbase_ws import CoinbaseTrade
from src.data.tick_store import TickStore


def make_trade(ts: pd.Timestamp, price: float, side: int = 1, trade_id: int = 1) -> CoinbaseTrade:
    return CoinbaseTrade(
        ts=ts,
        trade_id=trade_id,
        product_id="BTC-USD",
        price=price,
        size=0.01,
        side=side,
    )


def test_write_and_read_single_chunk(tmp_path: Path) -> None:
    store = TickStore(tmp_path, exchange="coinbase", product="BTC-USD", chunk_size=1000)

    base = pd.Timestamp("2026-04-30 10:00:00", tz="UTC")
    for i in range(50):
        store.append(make_trade(base + pd.Timedelta(seconds=i), 50_000 + i, trade_id=i))
    flushed = store.flush()
    assert flushed is not None
    assert flushed.exists()

    df = store.read_day(base.date())
    assert len(df) == 50
    assert df["price"].iloc[0] == 50_000
    assert df["price"].iloc[-1] == 50_049
    assert df["product_id"].iloc[0] == "BTC-USD"


def test_chunk_rollover_creates_multiple_files(tmp_path: Path) -> None:
    store = TickStore(tmp_path, exchange="coinbase", product="BTC-USD", chunk_size=10)

    base = pd.Timestamp("2026-04-30 10:00:00", tz="UTC")
    for i in range(35):
        store.append(make_trade(base + pd.Timedelta(seconds=i), 50_000 + i, trade_id=i))
    store.flush()

    day_dir = tmp_path / "coinbase" / "BTC-USD" / "2026-04-30"
    files = sorted(day_dir.glob("*.parquet"))
    assert len(files) == 4   # 10 + 10 + 10 + 5

    # Combined read returns all 35 ticks in order
    df = store.read_day(base.date())
    assert len(df) == 35
    assert df["trade_id"].is_monotonic_increasing


def test_read_range_filters_by_timestamp(tmp_path: Path) -> None:
    store = TickStore(tmp_path, exchange="coinbase", product="BTC-USD", chunk_size=1000)

    base = pd.Timestamp("2026-04-30 10:00:00", tz="UTC")
    for i in range(100):
        store.append(make_trade(base + pd.Timedelta(seconds=i), 50_000 + i, trade_id=i))
    store.flush()

    df = store.read_range(
        base + pd.Timedelta(seconds=10),
        base + pd.Timedelta(seconds=20),
    )
    assert len(df) == 10
    assert df["trade_id"].iloc[0] == 10
    assert df["trade_id"].iloc[-1] == 19


def test_empty_read_returns_empty_dataframe(tmp_path: Path) -> None:
    store = TickStore(tmp_path, exchange="coinbase", product="BTC-USD")
    df = store.read_day(pd.Timestamp("2026-01-01").date())
    assert df.empty
