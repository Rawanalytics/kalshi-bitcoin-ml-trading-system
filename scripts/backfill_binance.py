"""Backfill historical BTC-USDT trades from Binance into parquet.

Hits Binance's public aggTrades endpoint paginating BACKWARD from now (or a
specified end-time) through fromId rewinding. Each page returns up to 1000
aggregated trades. Writes parquet chunks under data/binance/{symbol}/{date}/.

Schema matches Coinbase tick data layout for downstream feature compatibility:
    ts: datetime UTC nanosecond precision
    price: float
    size: float
    side: int (+1 buyer-initiated / -1 seller-initiated)

Usage:
    python -m scripts.backfill_binance --hours 720 --symbol BTCUSDT

Public endpoint, no auth required. Binance rate limits aggTrades at weight 4
per request; 6000 weight per minute = ~1500 req/min ceiling. Script runs
~5-10 req/sec to stay well under.

About 30 days of BTC-USDT typically = ~30M aggregated trades = ~30K pages
x ~0.2s = ~100 minutes of wall clock.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from pathlib import Path

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rich.console import Console

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("binance_backfill")
console = Console()

BINANCE_BASE = "https://api.binance.us"   # was api.binance.com - blocked from US IPs (HTTP 451)

TICK_SCHEMA = pa.schema([
    ("ts", pa.timestamp("ns", tz="UTC")),
    ("price", pa.float64()),
    ("size", pa.float64()),
    ("side", pa.int8()),
])


async def fetch_aggtrades_page(
    client: httpx.AsyncClient,
    symbol: str,
    *,
    from_id: int | None = None,
    end_time_ms: int | None = None,
    limit: int = 1000,
) -> list[dict] | None:
    """Fetch one page of aggregated trades. Returns list of dicts or None on hard error."""
    params: dict = {"symbol": symbol, "limit": limit}
    if from_id is not None:
        params["fromId"] = from_id
    elif end_time_ms is not None:
        # When no fromId, use endTime to anchor the page
        params["endTime"] = end_time_ms
        # Binance also accepts startTime but we just want "before this ts"
        params["startTime"] = end_time_ms - 60 * 60 * 1000  # 1 hour window

    for attempt in range(5):
        try:
            resp = await client.get(f"{BINANCE_BASE}/api/v3/aggTrades", params=params)
        except httpx.RequestError as e:
            wait = 2 ** attempt
            log.warning("network error (%s); retry in %ss", e, wait)
            await asyncio.sleep(wait)
            continue
        if resp.status_code == 429 or resp.status_code == 418:
            # Rate limited - back off
            retry_after = int(resp.headers.get("retry-after", "10"))
            log.warning("rate limited (%d); sleeping %ds", resp.status_code, retry_after)
            await asyncio.sleep(retry_after)
            continue
        if resp.status_code != 200:
            log.warning("HTTP %d: %s", resp.status_code, resp.text[:200])
            await asyncio.sleep(2)
            continue
        return resp.json()
    log.error("Failed to fetch page after retries; giving up on this page")
    return None


def trade_to_row(t: dict) -> dict:
    """Convert Binance aggTrade JSON to our standard schema row.

    Binance fields:
        a: aggTradeId        (int)
        p: price             (string)
        q: quantity          (string)
        f: firstTradeId      (int)
        l: lastTradeId       (int)
        T: timestamp_ms      (int)
        m: maker_was_buyer   (bool)

    Convention: m=True means BUYER was maker (i.e. taker was SELLER) -> side = -1
                m=False means BUYER was taker -> side = +1
    """
    return {
        "ts": pd.Timestamp(int(t["T"]), unit="ms", tz="UTC"),
        "price": float(t["p"]),
        "size": float(t["q"]),
        "side": -1 if t.get("m", False) else 1,
    }


def write_chunk(rows: list[dict], base: Path, symbol: str, chunk_seq: int) -> Path:
    """Write a chunk to data/binance/{symbol}/{date}/{NNNNN}.parquet, grouped by date."""
    if not rows:
        return None
    df = pd.DataFrame(rows)
    last_path = None
    for day, day_df in df.groupby(df["ts"].dt.date):
        day_dir = base / "binance" / symbol / day.isoformat()
        day_dir.mkdir(parents=True, exist_ok=True)
        # Find next available chunk seq within this date dir
        existing = sorted(day_dir.glob("*.parquet"))
        if existing:
            try:
                last_seq = int(existing[-1].stem)
                seq = last_seq + 1
            except (ValueError, IndexError):
                seq = len(existing)
        else:
            seq = 0
        path = day_dir / f"{seq:05d}.parquet"
        table = pa.Table.from_pandas(day_df, schema=TICK_SCHEMA, preserve_index=False)
        pq.write_table(table, path, compression="snappy")
        last_path = path
    return last_path


async def backfill(
    symbol: str,
    hours: float,
    base_path: Path,
    chunk_size: int = 10_000,
    request_delay_s: float = 0.1,
) -> dict:
    end_time_ms = int(time.time() * 1000)
    start_time_ms = end_time_ms - int(hours * 3600 * 1000)

    log.info("Backfilling Binance %s | %s -> %s (%g hours)",
             symbol,
             pd.Timestamp(start_time_ms, unit="ms", tz="UTC"),
             pd.Timestamp(end_time_ms, unit="ms", tz="UTC"),
             hours)

    base_path.mkdir(parents=True, exist_ok=True)
    buffer: list[dict] = []
    n_pages = 0
    n_trades = 0
    chunks_written: list[Path] = []
    oldest_ts = None
    newest_ts = None

    cur_from_id: int | None = None  # if None we start with endTime; else paginate by fromId-1
    cur_end_ms: int | None = end_time_ms

    async with httpx.AsyncClient(timeout=20.0) as client:
        while True:
            page = await fetch_aggtrades_page(
                client, symbol, from_id=cur_from_id, end_time_ms=cur_end_ms,
            )
            if page is None:
                # Hard failure - stop and save what we have
                break
            if not page:
                # Empty page = we've reached the start of available history
                log.info("Empty page; reached end of available history.")
                break

            n_pages += 1

            # Filter by time window (Binance returns trades within startTime..endTime
            # for the time-anchored case, possibly extending past startTime)
            in_window = [t for t in page if t["T"] >= start_time_ms]
            if not in_window:
                log.info("All trades in page predate start_time; stopping.")
                break

            # Convert and append
            page_rows = [trade_to_row(t) for t in in_window]
            buffer.extend(page_rows)
            n_trades += len(page_rows)

            # Track time range
            page_oldest = min(t["T"] for t in in_window)
            page_newest = max(t["T"] for t in in_window)
            if oldest_ts is None or page_oldest < oldest_ts:
                oldest_ts = page_oldest
            if newest_ts is None or page_newest > newest_ts:
                newest_ts = page_newest

            # Decide pagination cursor for next page (rewind backward)
            min_agg_id = min(t["a"] for t in in_window)
            cur_from_id = min_agg_id - 1000  # request the 1000 trades before this batch
            if cur_from_id < 0:
                log.info("Reached aggTradeId 0; stopping.")
                break
            cur_end_ms = None  # subsequent pages use fromId only

            # Stop if we've gone before start_time
            if page_oldest <= start_time_ms:
                log.info("Reached start_time; stopping.")
                break

            # Flush buffer to disk if large enough
            if len(buffer) >= chunk_size:
                path = write_chunk(buffer, base_path, symbol, n_pages)
                if path is not None:
                    chunks_written.append(path)
                buffer = []

            if n_pages % 50 == 0:
                log.info("progress pages=%d trades=%d  cur_ts=%s",
                         n_pages, n_trades,
                         pd.Timestamp(page_oldest, unit="ms", tz="UTC"))

            await asyncio.sleep(request_delay_s)

    # Flush remaining buffer
    if buffer:
        path = write_chunk(buffer, base_path, symbol, n_pages + 1)
        if path is not None:
            chunks_written.append(path)

    return {
        "trades_fetched": n_trades,
        "pages": n_pages,
        "oldest_ts": pd.Timestamp(oldest_ts, unit="ms", tz="UTC") if oldest_ts else None,
        "newest_ts": pd.Timestamp(newest_ts, unit="ms", tz="UTC") if newest_ts else None,
        "files_written": chunks_written,
    }


async def main_async(args: argparse.Namespace) -> None:
    stats = await backfill(
        symbol=args.symbol,
        hours=args.hours,
        base_path=args.base_path,
        chunk_size=args.chunk_size,
        request_delay_s=args.request_delay,
    )
    console.print()
    console.print(f"[bold green]Binance backfill complete[/]")
    console.print(f"  Trades fetched : {stats['trades_fetched']:,}")
    console.print(f"  Pages          : {stats['pages']}")
    console.print(f"  Time range     : {stats['oldest_ts']}  ->  {stats['newest_ts']}")
    console.print(f"  Files written  : {len(stats['files_written'])}")
    console.print(f"  Output         : data/binance/{args.symbol}/")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hours", type=float, default=720.0,
                   help="How far back to fetch (default: 720 = 30 days).")
    p.add_argument("--symbol", default="BTCUSDT",
                   help="Binance symbol (default: BTCUSDT).")
    p.add_argument("--base-path", type=Path, default=Path("data"),
                   help="Tick store root (default: ./data).")
    p.add_argument("--chunk-size", type=int, default=10_000)
    p.add_argument("--request-delay", type=float, default=0.1,
                   help="Seconds between HTTP requests (default 0.1 = 10/sec).")
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
