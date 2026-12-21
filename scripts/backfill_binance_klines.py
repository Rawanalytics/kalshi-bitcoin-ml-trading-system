"""Backfill 1-second BTC OHLC kline data from Binance.US into parquet.

Switched from tick-level aggTrades (too sparse on Binance.US - ~1.5 trades/min)
to 1-second OHLC klines, which gives us a price-per-second regardless of
underlying trade volume. Plenty granular for cross-venue divergence features
(30s, 60s, 120s, 300s windows in v5).

Endpoint: https://api.binance.us/api/v3/klines
    symbol=BTCUSDT, interval=1s, startTime=ms, endTime=ms, limit=1000

Each kline row: [open_time_ms, open, high, low, close, volume, close_time_ms,
                 quote_volume, num_trades, taker_buy_base, taker_buy_quote, ignore]

Output: data/binance/BTCUSDT_klines_1s/{date}/{NNNNN}.parquet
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
log = logging.getLogger("binance_klines")
console = Console(width=200)

BINANCE_BASE = "https://api.binance.us"

KLINE_SCHEMA = pa.schema([
    ("ts", pa.timestamp("ns", tz="UTC")),       # open_time
    ("open", pa.float64()),
    ("high", pa.float64()),
    ("low", pa.float64()),
    ("close", pa.float64()),
    ("volume", pa.float64()),
    ("num_trades", pa.int32()),
])


async def fetch_klines_page(
    client: httpx.AsyncClient,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    *,
    limit: int = 1000,
) -> list[list] | None:
    """Fetch one batch of klines covering up to `limit` intervals starting at start_ms."""
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": limit,
    }
    for attempt in range(5):
        try:
            resp = await client.get(f"{BINANCE_BASE}/api/v3/klines", params=params)
        except httpx.RequestError as e:
            wait = 2 ** attempt
            log.warning("network error (%s); retry in %ss", e, wait)
            await asyncio.sleep(wait)
            continue
        if resp.status_code == 429 or resp.status_code == 418:
            retry_after = int(resp.headers.get("retry-after", "10"))
            log.warning("rate limited (%d); sleeping %ds", resp.status_code, retry_after)
            await asyncio.sleep(retry_after)
            continue
        if resp.status_code != 200:
            log.warning("HTTP %d: %s", resp.status_code, resp.text[:200])
            await asyncio.sleep(2)
            continue
        return resp.json()
    log.error("Failed page after retries; giving up.")
    return None


def kline_to_row(k: list) -> dict:
    """Convert raw Binance kline list to schema dict."""
    return {
        "ts": pd.Timestamp(int(k[0]), unit="ms", tz="UTC"),
        "open": float(k[1]),
        "high": float(k[2]),
        "low": float(k[3]),
        "close": float(k[4]),
        "volume": float(k[5]),
        "num_trades": int(k[8]),
    }


def write_chunk(rows: list[dict], base: Path, symbol: str) -> Path | None:
    if not rows:
        return None
    df = pd.DataFrame(rows)
    last_path = None
    for day, day_df in df.groupby(df["ts"].dt.date):
        day_dir = base / "binance" / f"{symbol}_klines_1s" / day.isoformat()
        day_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(day_dir.glob("*.parquet"))
        seq = (int(existing[-1].stem) + 1) if existing else 0
        path = day_dir / f"{seq:05d}.parquet"
        table = pa.Table.from_pandas(day_df, schema=KLINE_SCHEMA, preserve_index=False)
        pq.write_table(table, path, compression="snappy")
        last_path = path
    return last_path


async def backfill(
    symbol: str,
    interval: str,
    hours: float,
    base_path: Path,
    chunk_size: int = 60_000,   # 1 hour of 1s klines
    request_delay_s: float = 0.05,
) -> dict:
    end_ms = int(time.time() * 1000)
    start_ms = end_ms - int(hours * 3600 * 1000)

    log.info(
        "Backfilling Binance.US %s klines (interval=%s) | %s -> %s (%g hours)",
        symbol, interval,
        pd.Timestamp(start_ms, unit="ms", tz="UTC"),
        pd.Timestamp(end_ms, unit="ms", tz="UTC"),
        hours,
    )

    # Convert interval to ms for stepping
    interval_ms = {
        "1s": 1000, "1m": 60_000, "3m": 180_000, "5m": 300_000,
        "15m": 900_000, "30m": 1_800_000, "1h": 3_600_000,
    }.get(interval)
    if interval_ms is None:
        raise ValueError(f"Unsupported interval: {interval}")

    base_path.mkdir(parents=True, exist_ok=True)
    buffer: list[dict] = []
    n_pages = 0
    n_klines = 0
    chunks_written: list[Path] = []
    cur = start_ms

    async with httpx.AsyncClient(timeout=20.0) as client:
        while cur < end_ms:
            page_end = min(cur + 1000 * interval_ms, end_ms)
            klines = await fetch_klines_page(client, symbol, interval, cur, page_end)
            if klines is None:
                break
            if not klines:
                cur = page_end
                continue

            n_pages += 1
            rows = [kline_to_row(k) for k in klines]
            buffer.extend(rows)
            n_klines += len(rows)

            # Step forward - last kline's close_time + 1ms
            last_close_ms = int(klines[-1][6])
            cur = last_close_ms + 1

            if len(buffer) >= chunk_size:
                path = write_chunk(buffer, base_path, symbol)
                if path is not None:
                    chunks_written.append(path)
                buffer = []

            if n_pages % 100 == 0:
                pct = 100 * (cur - start_ms) / (end_ms - start_ms)
                log.info("progress pages=%d klines=%d (%.1f%% complete)",
                         n_pages, n_klines, pct)

            await asyncio.sleep(request_delay_s)

    if buffer:
        path = write_chunk(buffer, base_path, symbol)
        if path is not None:
            chunks_written.append(path)

    return {
        "klines_fetched": n_klines,
        "pages": n_pages,
        "files_written": chunks_written,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hours", type=float, default=720.0,
                   help="How far back to fetch (default: 720 = 30 days).")
    p.add_argument("--symbol", default="BTCUSDT",
                   help="Binance.US symbol (default: BTCUSDT).")
    p.add_argument("--interval", default="1m",
                   help="Kline interval. Binance.US min is 1m. Use 1m for cross-venue features at 60s+ windows.")
    p.add_argument("--base-path", type=Path, default=Path("data"))
    p.add_argument("--request-delay", type=float, default=0.05)
    args = p.parse_args()

    stats = asyncio.run(backfill(
        symbol=args.symbol,
        interval=args.interval,
        hours=args.hours,
        base_path=args.base_path,
        request_delay_s=args.request_delay,
    ))
    console.print()
    console.print(f"[bold green]Binance.US klines backfill complete[/]")
    console.print(f"  Klines fetched : {stats['klines_fetched']:,}")
    console.print(f"  Pages          : {stats['pages']}")
    console.print(f"  Files written  : {len(stats['files_written'])}")
    console.print(f"  Output         : data/binance/{args.symbol}_klines_1s/")


if __name__ == "__main__":
    main()
