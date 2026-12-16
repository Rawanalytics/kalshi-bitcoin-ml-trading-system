"""Chunked parquet storage for tick data.

Layout on disk:
    data/{exchange}/{product}/{YYYY-MM-DD}/{seq:05d}.parquet

Each chunk holds up to `chunk_size` ticks (default 10,000). When the chunk is
full, it's flushed to a new parquet file and the in-memory buffer resets.

Why chunked-parquet instead of one big rolling file:
- Crash-resistant. If the process dies mid-chunk, we lose at most `chunk_size`
  unflushed ticks; previously-written chunks remain intact (parquet writes the
  footer atomically per file).
- Append-only is simpler than maintaining a rolling open writer.
- Reads recombine cleanly: `pd.read_parquet(day_folder)` reads all chunks.
- New days roll over automatically by date prefix.

Read API:
    store.read_day(date)  -> pd.DataFrame of all ticks on that date
    store.read_range(start_ts, end_ts) -> pd.DataFrame (loads only needed days)
"""

from __future__ import annotations

import logging
from datetime import date as Date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.coinbase_ws import CoinbaseTrade

log = logging.getLogger(__name__)


# Pyarrow schema kept stable across ingestion runs so files concatenate cleanly.
TICK_SCHEMA = pa.schema(
    [
        ("ts", pa.timestamp("ns", tz="UTC")),
        ("trade_id", pa.int64()),
        ("product_id", pa.string()),
        ("price", pa.float64()),
        ("size", pa.float64()),
        ("side", pa.int8()),
    ]
)


class TickStore:
    """Append-only chunked parquet writer / reader for trade ticks.

    Use:
        store = TickStore(Path("data"), exchange="coinbase", product="BTC-USD")
        store.append(trade)
        ...
        store.flush()    # at shutdown
    """

    def __init__(
        self,
        base_path: Path,
        exchange: str,
        product: str,
        *,
        chunk_size: int = 10_000,
    ):
        self._root = Path(base_path) / exchange / product
        self._chunk_size = chunk_size
        self._buffer: list[CoinbaseTrade] = []

    # --- writing ------------------------------------------------------------

    def append(self, trade: CoinbaseTrade) -> Path | None:
        """Buffer one tick. If the buffer is full, flush and return new file's path."""
        self._buffer.append(trade)
        if len(self._buffer) >= self._chunk_size:
            return self.flush()
        return None

    def flush(self) -> Path | None:
        """Write the in-memory buffer to a new parquet chunk. No-op if empty."""
        if not self._buffer:
            return None

        # Group by date so a multi-day buffer (rare) flushes correctly.
        df = pd.DataFrame([t.to_dict() for t in self._buffer])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)

        # Most flushes are single-day; loop handles the day-rollover edge case.
        last_path: Path | None = None
        for day, day_df in df.groupby(df["ts"].dt.date):
            day_dir = self._day_dir(day)
            day_dir.mkdir(parents=True, exist_ok=True)
            seq = self._next_seq(day_dir)
            path = day_dir / f"{seq:05d}.parquet"
            table = pa.Table.from_pandas(day_df, schema=TICK_SCHEMA, preserve_index=False)
            pq.write_table(table, path, compression="snappy")
            last_path = path
            log.info("TickStore flushed %d ticks -> %s", len(day_df), path)

        self._buffer.clear()
        return last_path

    def close(self) -> None:
        self.flush()

    # --- reading ------------------------------------------------------------

    def read_day(self, day: Date) -> pd.DataFrame:
        """Read all ticks for a given date. Returns empty DataFrame if none."""
        day_dir = self._day_dir(day)
        if not day_dir.exists():
            return pd.DataFrame(
                columns=["ts", "trade_id", "product_id", "price", "size", "side"]
            )
        files = sorted(day_dir.glob("*.parquet"))
        if not files:
            return pd.DataFrame(
                columns=["ts", "trade_id", "product_id", "price", "size", "side"]
            )
        return pd.read_parquet(files)

    def read_range(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
        """Read all ticks with start_ts <= ts < end_ts (UTC)."""
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize("UTC")
        if end_ts.tzinfo is None:
            end_ts = end_ts.tz_localize("UTC")
        days = pd.date_range(start_ts.date(), end_ts.date(), freq="D")
        frames = [self.read_day(d.date()) for d in days]
        df = pd.concat([f for f in frames if not f.empty], ignore_index=True) if frames else pd.DataFrame()
        if df.empty:
            return df
        return df[(df["ts"] >= start_ts) & (df["ts"] < end_ts)].reset_index(drop=True)

    def latest_ticks(self, n: int = 1000) -> pd.DataFrame:
        """Return the most recent n ticks across whichever chunks contain them."""
        # Simple impl: read today and yesterday, take last n.
        today = pd.Timestamp.utcnow().date()
        yesterday = today - pd.Timedelta(days=1).to_pytimedelta()
        df = pd.concat(
            [self.read_day(yesterday), self.read_day(today)],
            ignore_index=True,
        )
        if df.empty:
            return df
        return df.sort_values("ts").tail(n).reset_index(drop=True)

    # --- helpers ------------------------------------------------------------

    def _day_dir(self, day: Date) -> Path:
        return self._root / day.isoformat()

    @staticmethod
    def _next_seq(day_dir: Path) -> int:
        existing = sorted(day_dir.glob("*.parquet"))
        if not existing:
            return 0
        last_stem = existing[-1].stem  # e.g. "00012"
        try:
            return int(last_stem) + 1
        except ValueError:
            return len(existing)
