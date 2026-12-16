"""Backfill historical Kalshi tick-level trade data - every individual trade
that happened on each KXBTC15M market, with actual fill price + side + size.

This unlocks v1 of the strategy: triple-barrier execution simulation needs
minute-by-minute (actually tick-level) YES/NO price evolution, not 1-min
candles.

Endpoint: GET /trade-api/v2/markets/trades?ticker={t}&limit=1000&cursor=...
(Public, no auth needed for market data)

We backfill one ticker at a time, iterating over markets we already have
candles for (so we know which tickers exist + are settled).

Output: data/kalshi/trades/{date}/{ticker}.parquet
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rich.console import Console

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("kalshi_trades")
console = Console()

KALSHI_PROD_BASE = "https://api.elections.kalshi.com/trade-api/v2"

TRADES_SCHEMA = pa.schema([
    ("ts", pa.timestamp("ns", tz="UTC")),
    ("market_ticker", pa.string()),
    ("trade_id", pa.string()),
    ("count", pa.int32()),
    ("yes_price", pa.int32()),
    ("no_price", pa.int32()),
    ("taker_side", pa.string()),
    ("signed_count", pa.int32()),  # +count if taker bought YES, -count if taker bought NO
])


def get_market_list_from_candles(base: Path) -> list[tuple[str, pd.Timestamp]]:
    """Read existing candle parquets to get (ticker, close_time) for backfill targets."""
    files = sorted(base.glob("*/*.parquet"))
    if not files:
        return []
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["end_period_ts"] = pd.to_datetime(df["end_period_ts"], utc=True)
    by_market = df.groupby("market_ticker")["end_period_ts"].max().reset_index()
    by_market = by_market.rename(columns={"end_period_ts": "close_ts"})
    return list(zip(by_market["market_ticker"], by_market["close_ts"]))


async def fetch_market_trades(
    client: httpx.AsyncClient, market_ticker: str
) -> list[dict] | None:
    """Fetch every trade for one market, paginating via cursor.

    Returns a list of trade dicts, or None if the endpoint doesn't recognize
    this market (404)."""
    all_trades: list[dict] = []
    cursor: str | None = None
    page = 0
    while True:
        params: dict = {"ticker": market_ticker, "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        try:
            resp = await client.get(f"{KALSHI_PROD_BASE}/markets/trades", params=params)
        except httpx.RequestError as e:
            log.warning("network error on %s page %d: %s", market_ticker, page, e)
            return None
        if resp.status_code == 404:
            return None
        if resp.status_code == 429:
            log.warning("rate limited on %s; sleeping 5s", market_ticker)
            await asyncio.sleep(5.0)
            continue
        if resp.status_code != 200:
            log.warning("HTTP %d on %s page %d: %s",
                        resp.status_code, market_ticker, page, resp.text[:200])
            return None
        body = resp.json()
        trades = body.get("trades", []) or []
        all_trades.extend(trades)
        page += 1
        cursor = body.get("cursor")
        if not cursor or not trades:
            break
        if page > 20:
            log.warning("breaking after 20 pages for %s (%d trades)", market_ticker, len(all_trades))
            break
    return all_trades


def _to_cents(d_str: str | None) -> int:
    """Kalshi '_dollars' string like '0.0010' -> integer cents (rounded). 0.0010 -> 0."""
    if d_str is None:
        return 0
    try:
        return int(round(float(d_str) * 100))
    except (ValueError, TypeError):
        return 0


def _to_int_from_fp(s: str | None) -> int:
    """Kalshi '_fp' string like '23.71' -> int (rounded). Fractional contracts."""
    if s is None:
        return 0
    try:
        return int(round(float(s)))
    except (ValueError, TypeError):
        return 0


def trade_to_row(trade: dict, ticker: str) -> dict:
    """Kalshi /markets/trades response uses _fp / _dollars string-encoded
    floats, NOT integer cents. Schema (verified empirically 2026-05-01):
        count_fp:           string float, fractional contract count
        yes_price_dollars:  string float, e.g. "0.4500" = 45 cents
        no_price_dollars:   string float, sums with yes_price_dollars to ~1.00
        taker_side:         "yes" or "no"
        created_time:       RFC 3339 UTC string
    """
    yes_price = _to_cents(trade.get("yes_price_dollars"))
    no_price = _to_cents(trade.get("no_price_dollars"))
    count = _to_int_from_fp(trade.get("count_fp"))
    taker_side = str(trade.get("taker_side", "")).lower()
    signed_count = count if taker_side == "yes" else -count

    return {
        "ts": pd.Timestamp(trade.get("created_time"), tz="UTC"),
        "market_ticker": ticker,
        "trade_id": str(trade.get("trade_id", "")),
        "count": count,
        "yes_price": yes_price,
        "no_price": no_price,
        "taker_side": taker_side,
        "signed_count": signed_count,
    }


def write_market_parquet(rows: list[dict], ticker: str, base: Path, close_ts: pd.Timestamp) -> Path:
    day_dir = base / close_ts.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    py_rows = []
    for r in rows:
        rr = dict(r)
        ts = rr.get("ts")
        if hasattr(ts, "to_pydatetime"):
            rr["ts"] = ts.to_pydatetime()
        py_rows.append(rr)
    table = pa.Table.from_pylist(py_rows, schema=TRADES_SCHEMA)
    path = day_dir / f"{ticker}.parquet"
    pq.write_table(table, path, compression="snappy")
    return path


async def main(concurrency: int) -> None:
    candles_base = Path("data/kalshi/candles")
    out_base = Path("data/kalshi/trades")
    out_base.mkdir(parents=True, exist_ok=True)

    targets = get_market_list_from_candles(candles_base)
    if not targets:
        console.print("[red]No candle data on disk. Run scripts.backfill_kalshi_candles first.[/]")
        return
    log.info("Found %d markets in candle data, will fetch trades for each", len(targets))

    sem = asyncio.Semaphore(concurrency)
    n_done = 0
    n_with_trades = 0
    n_total_trades = 0

    async def process_one(client: httpx.AsyncClient, ticker: str, close_ts: pd.Timestamp) -> None:
        nonlocal n_done, n_with_trades, n_total_trades
        async with sem:
            trades = await fetch_market_trades(client, ticker)
            n_done += 1
            if not trades:
                if n_done % 50 == 0:
                    log.info("progress %d/%d, %d with trades, %d total trades",
                             n_done, len(targets), n_with_trades, n_total_trades)
                return
            rows = [trade_to_row(t, ticker) for t in trades]
            try:
                write_market_parquet(rows, ticker, out_base, close_ts)
                n_with_trades += 1
                n_total_trades += len(rows)
            except Exception as e:
                log.warning("write failed for %s: %s", ticker, e)
            if n_done % 50 == 0:
                log.info("progress %d/%d, %d with trades, %d total trades",
                         n_done, len(targets), n_with_trades, n_total_trades)

    async with httpx.AsyncClient(timeout=15.0) as client:
        await asyncio.gather(*(process_one(client, t, c) for t, c in targets))

    console.print()
    console.print("[bold green]Trades backfill complete[/]")
    console.print(f"  Markets attempted   : {len(targets)}")
    console.print(f"  Markets with trades : {n_with_trades}")
    console.print(f"  Total trade rows    : {n_total_trades:,}")
    console.print(f"  Output              : {out_base}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    asyncio.run(main(concurrency=args.concurrency))
