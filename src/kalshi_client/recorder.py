"""Continuous Kalshi orderbook recorder for KXBTC15M markets.

Subscribes via WebSocket to every open KXBTC15M market, captures every
orderbook event (snapshots + deltas) as it arrives, and writes them to
chunked parquet under `data/kalshi/orderbook/{date}/`. Periodically also
writes a full reconstructed orderbook snapshot for fast point-in-time queries.

Designed to run as a long-lived process. Auto-reconnects on WS disconnect.
Auto-discovers newly-opened 15-min markets via REST polling.

Storage layout:
    data/kalshi/orderbook/2026-04-30/
        deltas_00000.parquet      # every individual orderbook event
        deltas_00001.parquet
        ...
        snapshots_00000.parquet   # periodic full-state snapshots
        ...

Delta schema: ts, market_ticker, event_type, side, price_cents, delta_contracts, sequence
Snapshot schema: ts, market_ticker, yes_levels_json, no_levels_json, sequence
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date as Date
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.kalshi_client import KalshiREST, load_config
from src.kalshi_client.websocket import KalshiWebSocket

log = logging.getLogger(__name__)


# --- schemas ---------------------------------------------------------------


DELTA_SCHEMA = pa.schema(
    [
        ("ts", pa.timestamp("ns", tz="UTC")),
        ("market_ticker", pa.string()),
        ("event_type", pa.string()),         # 'snapshot' or 'delta'
        ("side", pa.string()),               # 'yes' or 'no'
        ("price_cents", pa.int32()),
        ("delta_contracts", pa.float64()),   # signed; for snapshot rows = absolute size
        ("sequence", pa.int64()),
    ]
)

SNAPSHOT_SCHEMA = pa.schema(
    [
        ("ts", pa.timestamp("ns", tz="UTC")),
        ("market_ticker", pa.string()),
        ("yes_levels_json", pa.string()),    # {"price_cents": size, ...}
        ("no_levels_json", pa.string()),
        ("sequence", pa.int64()),
    ]
)


# --- in-memory orderbook state ---------------------------------------------


@dataclass
class OrderbookState:
    """Mutable per-market orderbook reconstruction.

    yes_levels and no_levels map price_cents -> contracts at that price.
    """

    market_ticker: str
    yes_levels: dict[int, float] = field(default_factory=dict)
    no_levels: dict[int, float] = field(default_factory=dict)
    last_sequence: int = 0

    def apply_snapshot(self, yes_pairs: list, no_pairs: list, seq: int) -> None:
        self.yes_levels.clear()
        self.no_levels.clear()
        for p_str, sz_str in yes_pairs:
            self.yes_levels[int(round(float(p_str) * 100))] = float(sz_str)
        for p_str, sz_str in no_pairs:
            self.no_levels[int(round(float(p_str) * 100))] = float(sz_str)
        self.last_sequence = seq

    def apply_delta(self, side: str, price_cents: int, delta: float, seq: int) -> None:
        target = self.yes_levels if side == "yes" else self.no_levels
        cur = target.get(price_cents, 0.0) + delta
        if cur <= 1e-9:
            target.pop(price_cents, None)
        else:
            target[price_cents] = cur
        self.last_sequence = seq


# --- chunked parquet writer ------------------------------------------------


class ChunkedParquetWriter:
    """Buffers rows in memory and flushes to a new parquet chunk per N rows
    (or per day rollover, whichever comes first)."""

    def __init__(
        self,
        base_path: Path,
        prefix: str,
        schema: pa.Schema,
        chunk_size: int = 5_000,
    ):
        self._base = Path(base_path)
        self._prefix = prefix
        self._schema = schema
        self._chunk_size = chunk_size
        self._buffer: list[dict] = []

    def append(self, row: dict) -> Path | None:
        self._buffer.append(row)
        if len(self._buffer) >= self._chunk_size:
            return self.flush()
        return None

    def flush(self) -> Path | None:
        if not self._buffer:
            return None
        # Group by date so a multi-day buffer flushes correctly.
        df = pd.DataFrame(self._buffer)
        df["ts"] = pd.to_datetime(df["ts"], utc=True)

        last_path: Path | None = None
        for day, day_df in df.groupby(df["ts"].dt.date):
            day_dir = self._base / day.isoformat()
            day_dir.mkdir(parents=True, exist_ok=True)
            seq = self._next_seq(day_dir)
            path = day_dir / f"{self._prefix}_{seq:05d}.parquet"
            table = pa.Table.from_pandas(day_df, schema=self._schema, preserve_index=False)
            pq.write_table(table, path, compression="snappy")
            last_path = path
            log.info("Flushed %d %s rows -> %s", len(day_df), self._prefix, path.name)

        self._buffer.clear()
        return last_path

    def _next_seq(self, day_dir: Path) -> int:
        existing = sorted(day_dir.glob(f"{self._prefix}_*.parquet"))
        if not existing:
            return 0
        try:
            return int(existing[-1].stem.split("_")[-1]) + 1
        except (ValueError, IndexError):
            return len(existing)


# --- the recorder ----------------------------------------------------------


class KalshiOrderbookRecorder:
    def __init__(
        self,
        base_path: Path,
        *,
        series_ticker: str = "KXBTC15M",
        snapshot_interval_s: float = 10.0,
        discovery_interval_s: float = 60.0,
        chunk_size: int = 5_000,
    ):
        self._base = Path(base_path) / "kalshi" / "orderbook"
        self._series_ticker = series_ticker
        self._snapshot_interval_s = snapshot_interval_s
        self._discovery_interval_s = discovery_interval_s

        self._books: dict[str, OrderbookState] = {}
        self._subscribed_tickers: set[str] = set()
        self._delta_writer = ChunkedParquetWriter(
            self._base, "deltas", DELTA_SCHEMA, chunk_size=chunk_size
        )
        self._snapshot_writer = ChunkedParquetWriter(
            self._base, "snapshots", SNAPSHOT_SCHEMA, chunk_size=max(1, chunk_size // 10)
        )

        self._stop = asyncio.Event()
        self._stats = {"deltas": 0, "snapshots_received": 0, "snapshots_written": 0,
                       "markets_subscribed": 0, "ws_reconnects": 0}

    async def run(self) -> None:
        cfg = load_config()
        ws = KalshiWebSocket(cfg)

        log.info("Starting Kalshi orderbook recorder | series=%s | output=%s",
                 self._series_ticker, self._base)

        ws_task = asyncio.create_task(self._ws_loop(ws, cfg))
        discovery_task = asyncio.create_task(self._discovery_loop(cfg, ws))
        snapshot_task = asyncio.create_task(self._snapshot_loop())

        try:
            await self._stop.wait()
        finally:
            log.info("Stopping recorder; flushing buffers...")
            for t in (ws_task, discovery_task, snapshot_task):
                t.cancel()
            await asyncio.gather(ws_task, discovery_task, snapshot_task, return_exceptions=True)
            await ws.close()
            self._delta_writer.flush()
            self._snapshot_writer.flush()
            log.info("Recorder stopped. Stats: %s", self._stats)

    def stop(self) -> None:
        self._stop.set()

    # --- WS loop ------------------------------------------------------------

    async def _ws_loop(self, ws: KalshiWebSocket, cfg) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            try:
                if ws._ws is None:
                    log.info("WS: connecting...")
                    await ws.connect()
                    log.info("WS: connected; subscribing to existing open markets...")
                    self._subscribed_tickers.clear()
                    # Re-discover & subscribe to any open markets right away
                    await self._refresh_subscriptions(cfg, ws)

                async for msg in ws:
                    self._handle_ws_message(msg)
                    backoff = 1.0   # reset on success
            except Exception as e:
                self._stats["ws_reconnects"] += 1
                log.warning("WS error type=%s (%s); reconnecting in %.1fs",
                            type(e).__name__, e, backoff)
                await ws.close()
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60.0)

    def _handle_ws_message(self, msg: dict[str, Any]) -> None:
        mtype = msg.get("type")
        payload = msg.get("msg", {})
        seq = int(msg.get("seq", 0))

        # DIAGNOSTIC: log any unexpected message types so we can debug silent failures.
        # The first time we see a type we don't handle, log it once at INFO so we know
        # it's coming through.
        if not hasattr(self, "_seen_msg_types"):
            self._seen_msg_types = set()
        if mtype not in self._seen_msg_types:
            self._seen_msg_types.add(mtype)
            log.info("WS first-seen message type=%r | sample keys=%s",
                     mtype, list(msg.keys()))
            if mtype not in ("orderbook_snapshot", "orderbook_delta"):
                # Show full payload for unfamiliar types - these often carry
                # error or subscription-status information
                log.info("WS unhandled type=%r full message=%s", mtype, msg)

        if mtype == "orderbook_snapshot":
            ticker = payload.get("market_ticker")
            if not ticker:
                return
            book = self._books.setdefault(ticker, OrderbookState(market_ticker=ticker))
            yes_pairs = payload.get("yes_dollars_fp", []) or []
            no_pairs = payload.get("no_dollars_fp", []) or []
            book.apply_snapshot(yes_pairs, no_pairs, seq)
            self._stats["snapshots_received"] += 1

            # Also persist this snapshot's individual levels to the deltas file
            # as event_type='snapshot', so the tape is fully self-describing.
            ts = pd.Timestamp.utcnow().tz_convert("UTC")
            for p_str, sz_str in yes_pairs:
                self._delta_writer.append(
                    {"ts": ts, "market_ticker": ticker, "event_type": "snapshot",
                     "side": "yes", "price_cents": int(round(float(p_str) * 100)),
                     "delta_contracts": float(sz_str), "sequence": seq}
                )
            for p_str, sz_str in no_pairs:
                self._delta_writer.append(
                    {"ts": ts, "market_ticker": ticker, "event_type": "snapshot",
                     "side": "no", "price_cents": int(round(float(p_str) * 100)),
                     "delta_contracts": float(sz_str), "sequence": seq}
                )
        elif mtype == "orderbook_delta":
            ticker = payload.get("market_ticker")
            if not ticker:
                return
            book = self._books.setdefault(ticker, OrderbookState(market_ticker=ticker))
            side = str(payload.get("side", ""))
            price_cents = int(round(float(payload.get("price_dollars", "0")) * 100))
            delta = float(payload.get("delta_fp", "0"))
            book.apply_delta(side, price_cents, delta, seq)
            self._stats["deltas"] += 1

            # Use the message's own ts if provided, else now
            ts_str = payload.get("ts")
            ts = pd.Timestamp(ts_str) if ts_str else pd.Timestamp.utcnow().tz_convert("UTC")
            self._delta_writer.append(
                {"ts": ts, "market_ticker": ticker, "event_type": "delta",
                 "side": side, "price_cents": price_cents,
                 "delta_contracts": delta, "sequence": seq}
            )

    # --- snapshot loop ------------------------------------------------------

    async def _snapshot_loop(self) -> None:
        """Every N seconds, take a snapshot of every market's reconstructed
        book state and append to the snapshot tape."""
        while not self._stop.is_set():
            try:
                await asyncio.sleep(self._snapshot_interval_s)
            except asyncio.CancelledError:
                break
            ts = pd.Timestamp.utcnow().tz_convert("UTC")
            for ticker, book in list(self._books.items()):
                self._snapshot_writer.append(
                    {
                        "ts": ts,
                        "market_ticker": ticker,
                        "yes_levels_json": json.dumps(
                            {str(k): v for k, v in sorted(book.yes_levels.items())}
                        ),
                        "no_levels_json": json.dumps(
                            {str(k): v for k, v in sorted(book.no_levels.items())}
                        ),
                        "sequence": book.last_sequence,
                    }
                )
                self._stats["snapshots_written"] += 1

    # --- discovery loop -----------------------------------------------------

    async def _discovery_loop(self, cfg, ws: KalshiWebSocket) -> None:
        """Every minute, list open KXBTC15M markets and subscribe to any new ones."""
        while not self._stop.is_set():
            try:
                await self._refresh_subscriptions(cfg, ws)
            except Exception as e:
                log.warning("Discovery error: %s", e)
            try:
                await asyncio.sleep(self._discovery_interval_s)
            except asyncio.CancelledError:
                break

    async def _refresh_subscriptions(self, cfg, ws: KalshiWebSocket) -> None:
        async with KalshiREST(cfg) as api:
            resp = await api.get_markets(
                series_ticker=self._series_ticker, status="open", limit=50
            )
            tickers = [m.get("ticker") for m in (resp.get("markets") or []) if m.get("ticker")]

        new_tickers = [t for t in tickers if t not in self._subscribed_tickers]
        if not new_tickers:
            return

        log.info("Subscribing to %d new markets: %s",
                 len(new_tickers), ", ".join(new_tickers[:5]) +
                 (f", ... ({len(new_tickers)-5} more)" if len(new_tickers) > 5 else ""))

        if ws._ws is not None:
            await ws.subscribe(["orderbook_delta"], market_tickers=new_tickers)
            log.info("WS subscribe sent for %d markets (channel=orderbook_delta)",
                     len(new_tickers))
            self._subscribed_tickers.update(new_tickers)
            self._stats["markets_subscribed"] = len(self._subscribed_tickers)
        else:
            log.warning("Cannot subscribe - WS not connected (ws._ws is None)")
