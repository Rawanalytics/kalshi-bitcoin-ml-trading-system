"""Verify the OrderbookState reconstruction and the chunked parquet writer."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.kalshi_client.recorder import (
    DELTA_SCHEMA,
    SNAPSHOT_SCHEMA,
    ChunkedParquetWriter,
    OrderbookState,
)


# --- OrderbookState tests --------------------------------------------------


def test_apply_snapshot_replaces_state() -> None:
    state = OrderbookState(market_ticker="X")
    state.yes_levels[10] = 5.0   # stale
    state.apply_snapshot(
        yes_pairs=[["0.5000", "3.00"], ["0.4900", "1.00"]],
        no_pairs=[["0.6000", "2.00"]],
        seq=1,
    )
    assert state.yes_levels == {50: 3.0, 49: 1.0}
    assert state.no_levels == {60: 2.0}
    assert state.last_sequence == 1


def test_apply_delta_increments_level() -> None:
    state = OrderbookState(market_ticker="X")
    state.apply_snapshot([["0.5000", "3.00"]], [], seq=1)
    state.apply_delta(side="yes", price_cents=50, delta=2.0, seq=2)
    assert state.yes_levels == {50: 5.0}
    assert state.last_sequence == 2


def test_apply_delta_removes_level_when_zero() -> None:
    state = OrderbookState(market_ticker="X")
    state.apply_snapshot([["0.5000", "3.00"]], [], seq=1)
    state.apply_delta(side="yes", price_cents=50, delta=-3.0, seq=2)
    assert state.yes_levels == {}


def test_apply_delta_at_new_price() -> None:
    state = OrderbookState(market_ticker="X")
    state.apply_delta(side="no", price_cents=42, delta=1.0, seq=1)
    assert state.no_levels == {42: 1.0}


# --- ChunkedParquetWriter tests --------------------------------------------


def test_chunked_writer_flushes_at_chunk_size(tmp_path: Path) -> None:
    writer = ChunkedParquetWriter(
        tmp_path / "kalshi", "deltas", DELTA_SCHEMA, chunk_size=5
    )

    base = pd.Timestamp("2026-04-30T20:00:00Z")
    for i in range(7):
        writer.append({
            "ts": base + pd.Timedelta(seconds=i),
            "market_ticker": "X",
            "event_type": "delta",
            "side": "yes",
            "price_cents": 50,
            "delta_contracts": 1.0,
            "sequence": i,
        })
    writer.flush()

    files = sorted((tmp_path / "kalshi" / "2026-04-30").glob("deltas_*.parquet"))
    assert len(files) == 2     # 5 + 2

    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    assert len(df) == 7
    assert df["sequence"].is_monotonic_increasing


def test_chunked_writer_groups_by_day(tmp_path: Path) -> None:
    writer = ChunkedParquetWriter(
        tmp_path / "kalshi", "snapshots", SNAPSHOT_SCHEMA, chunk_size=100
    )

    writer.append({
        "ts": pd.Timestamp("2026-04-29T23:59:00Z"),
        "market_ticker": "X",
        "yes_levels_json": json.dumps({"50": 3.0}),
        "no_levels_json": json.dumps({}),
        "sequence": 1,
    })
    writer.append({
        "ts": pd.Timestamp("2026-04-30T00:01:00Z"),
        "market_ticker": "X",
        "yes_levels_json": json.dumps({"50": 4.0}),
        "no_levels_json": json.dumps({}),
        "sequence": 2,
    })
    writer.flush()

    files_29 = list((tmp_path / "kalshi" / "2026-04-29").glob("*.parquet"))
    files_30 = list((tmp_path / "kalshi" / "2026-04-30").glob("*.parquet"))
    assert len(files_29) == 1
    assert len(files_30) == 1


def test_chunked_writer_empty_flush_is_noop(tmp_path: Path) -> None:
    writer = ChunkedParquetWriter(tmp_path, "deltas", DELTA_SCHEMA, chunk_size=10)
    assert writer.flush() is None
    assert not list(tmp_path.glob("**/*.parquet"))
