"""Backfill historical Bybit BTCUSDT perpetual liquidation events.

Bybit publishes daily liquidation archives at:
    https://public.bybit.com/liquidations/{symbol}/{symbol}{YYYY-MM-DD}.csv.gz

Each CSV row is one liquidation event:
    timestamp (epoch ms), symbol, side, qty, price

A liquidation = a leveraged position got force-closed because margin ran out.
Side semantics for Bybit perpetuals:
    side='Buy'  -> SHORT got liquidated -> forced BUY pressure on the order book
    side='Sell' -> LONG got liquidated  -> forced SELL pressure on the order book

So for our purposes:
    'Buy' liq event = bullish forced flow (shorts panicking)
    'Sell' liq event = bearish forced flow (longs panicking)

Liquidations cluster during sharp BTC moves - when many leveraged positions
get blown out at once, the cascade itself drives more price impact, creating
predictable overshoots that mean-revert. This is structurally different from
discretionary flow and may carry alpha that retail Kalshi participants don't see.

Output: data/bybit/liquidations/{date}/BTCUSDT.parquet
Schema: ts (UTC ns), side (str), qty (float), price (float), forced_side (int +1/-1)
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import io
import logging
from datetime import date, datetime, timedelta, timezone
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
log = logging.getLogger("bybit_liq")
console = Console(width=200)

BYBIT_LIQ_BASE = "https://public.bybit.com/liquidations"

LIQ_SCHEMA = pa.schema([
    ("ts", pa.timestamp("ns", tz="UTC")),
    ("side", pa.string()),         # 'Buy' or 'Sell' (the side of the liquidation order Bybit submits)
    ("qty", pa.float64()),         # contract size in BTC
    ("price", pa.float64()),       # liquidation price USDT
    ("forced_side", pa.int8()),    # +1 = bullish forced flow (short squeezed), -1 = bearish (long blown)
])


async def fetch_one_day(
    client: httpx.AsyncClient, symbol: str, day: date
) -> bytes | None:
    """Fetch the gzipped CSV for one day. Returns raw bytes or None on miss."""
    fname = f"{symbol}{day.isoformat()}.csv.gz"
    url = f"{BYBIT_LIQ_BASE}/{symbol}/{fname}"
    for attempt in range(3):
        try:
            resp = await client.get(url, timeout=30.0)
        except httpx.RequestError as e:
            log.warning("network error %s on %s; retry", e, day)
            await asyncio.sleep(2)
            continue
        if resp.status_code == 404:
            log.info("no archive for %s (404)", day)
            return None
        if resp.status_code != 200:
            log.warning("HTTP %d for %s: %s", resp.status_code, day, resp.text[:200])
            await asyncio.sleep(2)
            continue
        return resp.content
    return None


def parse_csv_to_df(raw_gz: bytes) -> pd.DataFrame:
    """Decompress and parse the CSV, return a DataFrame with the standard schema."""
    with gzip.open(io.BytesIO(raw_gz), "rt") as f:
        df = pd.read_csv(f)
    # Bybit CSV columns vary by archive vintage. Common columns:
    #   timestamp, symbol, side, size (or qty), price
    df.columns = [c.strip().lower() for c in df.columns]

    # Find timestamp column
    ts_col = None
    for cand in ["timestamp", "time", "ts"]:
        if cand in df.columns:
            ts_col = cand
            break
    if ts_col is None:
        raise ValueError(f"no timestamp col in: {df.columns.tolist()}")

    # Find size/qty column
    qty_col = None
    for cand in ["size", "qty", "quantity"]:
        if cand in df.columns:
            qty_col = cand
            break
    if qty_col is None:
        raise ValueError(f"no qty col in: {df.columns.tolist()}")

    # Side column
    if "side" not in df.columns:
        raise ValueError(f"no side col in: {df.columns.tolist()}")

    # Price column
    if "price" not in df.columns:
        raise ValueError(f"no price col in: {df.columns.tolist()}")

    # Convert timestamp - Bybit gives seconds since epoch (some archives) or ms
    # Heuristic: if median > 1e12, it's milliseconds; if > 1e9, it's seconds
    ts_vals = df[ts_col].astype(float)
    if ts_vals.median() > 1e12:
        df["ts"] = pd.to_datetime(ts_vals, unit="ms", utc=True)
    elif ts_vals.median() > 1e9:
        df["ts"] = pd.to_datetime(ts_vals, unit="s", utc=True)
    else:
        df["ts"] = pd.to_datetime(ts_vals, utc=True)

    # forced_side: Bybit liquidation 'side' = the side they submit to close the
    # underlying position. Buy liq -> short was liquidated -> shorts capitulating ->
    # bullish forced flow -> forced_side = +1.
    df["side"] = df["side"].astype(str)
    df["forced_side"] = df["side"].apply(
        lambda s: 1 if s.lower().startswith("b") else -1
    ).astype("int8")
    df["qty"] = df[qty_col].astype(float)
    df["price"] = df["price"].astype(float)

    return df[["ts", "side", "qty", "price", "forced_side"]]


def write_day_parquet(df: pd.DataFrame, base: Path, symbol: str, day: date) -> Path:
    day_dir = base / "bybit" / "liquidations" / day.isoformat()
    day_dir.mkdir(parents=True, exist_ok=True)
    path = day_dir / f"{symbol}.parquet"
    table = pa.Table.from_pandas(df, schema=LIQ_SCHEMA, preserve_index=False)
    pq.write_table(table, path, compression="snappy")
    return path


async def backfill(
    symbol: str, days: int, base_path: Path, request_delay_s: float = 0.2
) -> dict:
    today = datetime.now(timezone.utc).date()
    start_day = today - timedelta(days=days)
    log.info("Backfilling Bybit liquidations | %s -> %s (%d days, symbol=%s)",
             start_day, today, days, symbol)
    base_path.mkdir(parents=True, exist_ok=True)

    n_days_fetched = 0
    n_days_missing = 0
    n_total_events = 0
    files_written: list[Path] = []

    async with httpx.AsyncClient() as client:
        cur = start_day
        while cur <= today:
            raw = await fetch_one_day(client, symbol, cur)
            if raw is None:
                n_days_missing += 1
                cur += timedelta(days=1)
                continue
            try:
                df = parse_csv_to_df(raw)
            except Exception as e:
                log.warning("parse error on %s: %s", cur, e)
                cur += timedelta(days=1)
                continue
            if df.empty:
                cur += timedelta(days=1)
                continue
            path = write_day_parquet(df, base_path, symbol, cur)
            files_written.append(path)
            n_total_events += len(df)
            n_days_fetched += 1
            log.info("  %s: %d liq events  (cumulative: %d events, %d days)",
                     cur, len(df), n_total_events, n_days_fetched)
            cur += timedelta(days=1)
            await asyncio.sleep(request_delay_s)

    return {
        "days_fetched": n_days_fetched,
        "days_missing": n_days_missing,
        "total_events": n_total_events,
        "files_written": files_written,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", type=int, default=30,
                   help="Days of history to fetch (default: 30).")
    p.add_argument("--symbol", default="BTCUSDT",
                   help="Bybit perpetual symbol (default: BTCUSDT).")
    p.add_argument("--base-path", type=Path, default=Path("data"))
    args = p.parse_args()
    stats = asyncio.run(backfill(args.symbol, args.days, args.base_path))
    console.print()
    console.print(f"[bold green]Bybit liquidations backfill complete[/]")
    console.print(f"  Days fetched   : {stats['days_fetched']}")
    console.print(f"  Days missing   : {stats['days_missing']}")
    console.print(f"  Total events   : {stats['total_events']:,}")
    console.print(f"  Files written  : {len(stats['files_written'])}")
    console.print(f"  Output         : data/bybit/liquidations/")


if __name__ == "__main__":
    main()
