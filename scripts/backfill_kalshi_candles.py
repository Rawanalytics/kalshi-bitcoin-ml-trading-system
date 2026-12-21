"""Backfill historical KXBTC15M candlestick data via Kalshi's public REST API.

Hits prod (`api.elections.kalshi.com`) directly with no auth - market-data
endpoints are public. This is the right path because demo orderbooks are too
sparse to use for joint-dataset construction (verified 2026-05-01).

Output layout:
    data/kalshi/candles/{date}/{market_ticker}.parquet

Each parquet has 1-minute OHLC + bid/ask + volume rows over the market's
~15-min lifetime. The market ticker encodes the close time, so we can
reconstruct timestamps even if individual candle ts is missing.

Usage:
    python -m scripts.backfill_kalshi_candles --days 7
    python -m scripts.backfill_kalshi_candles --days 1 --period 1
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rich.console import Console

ET = ZoneInfo("America/New_York")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("kalshi_candles")
console = Console()

# Kalshi prod public market-data endpoints (no auth required)
KALSHI_PROD_BASE = "https://api.elections.kalshi.com/trade-api/v2"

CANDLES_SCHEMA = pa.schema(
    [
        ("market_ticker", pa.string()),
        ("end_period_ts", pa.timestamp("s", tz="UTC")),
        ("yes_open", pa.int32()),
        ("yes_high", pa.int32()),
        ("yes_low", pa.int32()),
        ("yes_close", pa.int32()),
        ("yes_mean", pa.int32()),
        ("yes_bid_open", pa.int32()),
        ("yes_bid_close", pa.int32()),
        ("yes_ask_open", pa.int32()),
        ("yes_ask_close", pa.int32()),
        ("volume", pa.int64()),
        ("open_interest", pa.int64()),
    ]
)


def construct_ticker(close_ts_utc: datetime) -> str:
    """Build canonical KXBTC15M ticker for a market closing at `close_ts_utc` (UTC, 15-min aligned).

    IMPORTANT: Kalshi's ticker timestamps are in America/New_York time, NOT UTC.
    Format: KXBTC15M-{YY}{MMM}{DD}{HHMM_ET}-{MM_ET}
    Example: 2026-05-01 23:45 UTC == 2026-05-01 19:45 EDT -> KXBTC15M-26MAY011945-45
    """
    et = close_ts_utc.astimezone(ET)
    yy = et.strftime("%y")
    mmm = et.strftime("%b").upper()
    dd = et.strftime("%d")
    hhmm = et.strftime("%H%M")
    minute_suffix = et.strftime("%M")
    return f"KXBTC15M-{yy}{mmm}{dd}{hhmm}-{minute_suffix}"


def _to_cents(d_str: str | None) -> int | None:
    """Convert a Kalshi '_dollars' string like '0.4600' to integer cents (46)."""
    if d_str is None:
        return None
    try:
        return int(round(float(d_str) * 100))
    except (ValueError, TypeError):
        return None


def _to_int_from_fp(s: str | None) -> int:
    """Convert a Kalshi '_fp' string-encoded float to int (truncated)."""
    if s is None:
        return 0
    try:
        return int(float(s))
    except (ValueError, TypeError):
        return 0


def candle_to_row(candle: dict, market_ticker: str) -> dict:
    """Flatten one Kalshi candle JSON record into our parquet schema row.

    Kalshi schema (as of 2026-05):
        end_period_ts: int (unix seconds)
        open_interest_fp: str (e.g., '25770.24')
        volume_fp: str
        price: { open_dollars, high_dollars, low_dollars, close_dollars, mean_dollars, previous_dollars }
        yes_bid: { open_dollars, high_dollars, low_dollars, close_dollars }
        yes_ask: { open_dollars, high_dollars, low_dollars, close_dollars }

    Some candles (e.g., post-settlement minutes with no trades) only have
    `previous_dollars` under price - we fall back to that for close.
    """
    price = candle.get("price") or {}
    yb = candle.get("yes_bid") or {}
    ya = candle.get("yes_ask") or {}

    yes_close = _to_cents(price.get("close_dollars")) or _to_cents(price.get("previous_dollars"))

    return {
        "market_ticker": market_ticker,
        "end_period_ts": pd.Timestamp(candle.get("end_period_ts", 0), unit="s", tz="UTC"),
        "yes_open": _to_cents(price.get("open_dollars")),
        "yes_high": _to_cents(price.get("high_dollars")),
        "yes_low": _to_cents(price.get("low_dollars")),
        "yes_close": yes_close,
        "yes_mean": _to_cents(price.get("mean_dollars")),
        "yes_bid_open": _to_cents(yb.get("open_dollars")),
        "yes_bid_close": _to_cents(yb.get("close_dollars")),
        "yes_ask_open": _to_cents(ya.get("open_dollars")),
        "yes_ask_close": _to_cents(ya.get("close_dollars")),
        "volume": _to_int_from_fp(candle.get("volume_fp")),
        "open_interest": _to_int_from_fp(candle.get("open_interest_fp")),
    }


async def fetch_market_candles(
    client: httpx.AsyncClient,
    market_ticker: str,
    *,
    start_ts: int,
    end_ts: int,
    period: int = 1,
) -> list[dict] | None:
    """Fetch candles for one market. Returns None if 404 (market doesn't exist)."""
    url = f"{KALSHI_PROD_BASE}/series/KXBTC15M/markets/{market_ticker}/candlesticks"
    try:
        resp = await client.get(
            url,
            params={"start_ts": start_ts, "end_ts": end_ts, "period_interval": period},
        )
    except httpx.RequestError as e:
        log.warning("network error for %s: %s", market_ticker, e)
        return None

    if resp.status_code == 404:
        return None
    if resp.status_code == 429:
        # Rate limited - back off and retry once
        log.warning("rate limited on %s; sleeping 5s", market_ticker)
        await asyncio.sleep(5.0)
        resp = await client.get(
            url,
            params={"start_ts": start_ts, "end_ts": end_ts, "period_interval": period},
        )
    if resp.status_code != 200:
        log.warning("HTTP %d on %s: %s", resp.status_code, market_ticker, resp.text[:200])
        return None
    body = resp.json()
    return body.get("candlesticks", []) or []


def write_market_parquet(rows: list[dict], market_ticker: str, base: Path, close_ts: datetime) -> Path:
    """Write candles for one market to its day's directory."""
    day_dir = base / close_ts.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    # Use pyarrow's from_pylist for null-safe conversion (pandas can't hold null int32).
    # Convert pd.Timestamp values to native datetime so pyarrow can map to timestamp[s, UTC].
    py_rows = []
    for r in rows:
        rr = dict(r)
        ts = rr.get("end_period_ts")
        if hasattr(ts, "to_pydatetime"):
            rr["end_period_ts"] = ts.to_pydatetime()
        py_rows.append(rr)
    table = pa.Table.from_pylist(py_rows, schema=CANDLES_SCHEMA)
    path = day_dir / f"{market_ticker}.parquet"
    pq.write_table(table, path, compression="snappy")
    return path


async def main(days: int, period: int, concurrency: int) -> None:
    # Round 'now' DOWN to nearest 15-min boundary, then count back `days` days.
    # IMPORTANT: also round start_close DOWN to a 15-min boundary. Without this,
    # values like --days 0.3 (=432 min, not a multiple of 15) produce a start_ts
    # offset by 3/12 min and ALL generated ticker boundaries are misaligned -
    # the entire backfill returns 404 because no real Kalshi market closes at
    # minutes :03/:18/:33/:48 (real markets close at :00/:15/:30/:45).
    now = datetime.now(tz=timezone.utc).replace(second=0, microsecond=0)
    now -= timedelta(minutes=now.minute % 15)
    end_close = now
    start_close = end_close - timedelta(days=days)
    start_close = start_close.replace(second=0, microsecond=0)
    start_close -= timedelta(minutes=start_close.minute % 15)

    base = Path("data/kalshi/candles")
    base.mkdir(parents=True, exist_ok=True)

    log.info(
        "Backfilling KXBTC15M candles via prod public API | "
        "%s -> %s (%d days, %d-min candles)",
        start_close.isoformat(),
        end_close.isoformat(),
        days,
        period,
    )

    # Build list of market close times (every 15 min)
    boundaries: list[datetime] = []
    cur = start_close
    while cur < end_close:
        boundaries.append(cur)
        cur += timedelta(minutes=15)
    log.info("Will attempt %d markets", len(boundaries))

    sem = asyncio.Semaphore(concurrency)
    n_attempted = 0
    n_found = 0
    n_rows_total = 0

    async def process_one(close_ts: datetime, client: httpx.AsyncClient) -> None:
        nonlocal n_attempted, n_found, n_rows_total
        ticker = construct_ticker(close_ts)
        # Fetch a wide window so we don't miss edge candles
        start_ts = int(close_ts.timestamp()) - 16 * 60
        end_ts = int(close_ts.timestamp()) + 60

        async with sem:
            candles = await fetch_market_candles(
                client, ticker, start_ts=start_ts, end_ts=end_ts, period=period
            )
            n_attempted += 1
            if candles is None or not candles:
                return
            rows = [candle_to_row(c, ticker) for c in candles]
            try:
                write_market_parquet(rows, ticker, base, close_ts)
            except Exception as e:
                log.warning("parquet write failed for %s: %s", ticker, e)
                return
            n_found += 1
            n_rows_total += len(rows)
            if n_found % 25 == 0:
                log.info(
                    "progress: attempted=%d found=%d (%.1f%%) rows=%d",
                    n_attempted, n_found, 100 * n_found / max(n_attempted, 1), n_rows_total,
                )

    async with httpx.AsyncClient(timeout=15.0) as client:
        await asyncio.gather(*(process_one(t, client) for t in boundaries))

    console.print()
    console.print(f"[bold green]Backfill complete[/]")
    console.print(f"  Markets attempted : {n_attempted}")
    console.print(f"  Markets found     : {n_found} ({100*n_found/max(n_attempted,1):.1f}%)")
    console.print(f"  Total candle rows : {n_rows_total:,}")
    console.print(f"  Output            : {base}/")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", type=float, default=3.0,
                   help="How many days back to fetch (default: 3).")
    p.add_argument("--period", type=int, default=1, choices=[1, 60, 1440],
                   help="Candle period in minutes (default: 1).")
    p.add_argument("--concurrency", type=int, default=8,
                   help="Max concurrent HTTP requests (default: 8).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main(days=args.days, period=args.period, concurrency=args.concurrency))
