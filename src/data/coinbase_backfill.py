"""Historical BTC trade backfill from Coinbase Exchange public REST API.

Endpoint:
    GET https://api.exchange.coinbase.com/products/BTC-USD/trades

Behavior:
    - Returns up to 1,000 most recent trades per page.
    - Pagination via the 'after' query param using a trade_id cursor.
    - 'after' returns trades WITH SMALLER trade_id (older trades).
    - No auth required for public market data.

Rate limit: 10 requests / second public, but we throttle ourselves to ~5/sec
to be polite. At 1,000 trades/page and high BTC trade volume, expect
~30s-2min of trades per page in active hours.

Output: writes into the same parquet TickStore the live ingester uses,
so backtest data and live data are interchangeable.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

from src.data.coinbase_ws import CoinbaseTrade
from src.data.tick_store import TickStore

log = logging.getLogger(__name__)

COINBASE_EXCHANGE_REST = "https://api.exchange.coinbase.com"


async def fetch_trades_page(
    client: httpx.AsyncClient,
    *,
    product: str,
    after_trade_id: int | None = None,
    limit: int = 1000,
    max_retries: int = 5,
) -> list[dict]:
    """Fetch one page of trades. If after_trade_id is None, returns most recent.

    Retries on httpx.TimeoutException and httpx.NetworkError with exponential
    backoff, so transient network blips don't kill long backfills.
    """
    params: dict[str, str | int] = {"limit": limit}
    if after_trade_id is not None:
        params["after"] = after_trade_id

    backoff = 1.0
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = await client.get(f"/products/{product}/trades", params=params)
            resp.raise_for_status()
            return resp.json()
        except (httpx.TimeoutException, httpx.NetworkError) as e:
            last_exc = e
            if attempt < max_retries - 1:
                log.warning(
                    "fetch_trades_page transient error (%s), retrying in %.1fs (attempt %d/%d)",
                    type(e).__name__, backoff, attempt + 1, max_retries,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
            else:
                raise
    raise last_exc if last_exc else RuntimeError("fetch_trades_page exhausted retries")


def _trade_from_payload(t: dict, product: str) -> CoinbaseTrade:
    """Convert one /trades JSON record into our normalized CoinbaseTrade."""
    side_str = str(t.get("side", "")).upper()
    # On Coinbase Exchange /trades, 'side' is the MAKER side. So when side=='buy'
    # the maker was a buyer -> the taker (aggressor) was a seller -> trade went DOWN.
    # We want side = +1 for buyer-initiated (taker bought, price ticked up),
    # which means MAKER was sell. So invert here.
    if side_str == "SELL":
        signed = 1   # taker bought
    elif side_str == "BUY":
        signed = -1  # taker sold
    else:
        signed = 0
    return CoinbaseTrade(
        ts=pd.Timestamp(t["time"]),
        trade_id=int(t["trade_id"]),
        product_id=product,
        price=float(t["price"]),
        size=float(t["size"]),
        side=signed,
    )


async def backfill_to_tick_store(
    *,
    base_path: Path,
    product: str = "BTC-USD",
    hours: float = 2.0,
    chunk_size: int = 10_000,
    polite_delay_s: float = 0.20,    # ~5 req/sec
    page_limit: int = 1000,
) -> dict:
    """Walk Coinbase /trades backwards until we cross the start cutoff timestamp.

    Returns a stats dict: {trades_fetched, pages, oldest_ts, newest_ts, files_written}.
    """
    cutoff = datetime.now(timezone.utc) - pd.Timedelta(hours=hours).to_pytimedelta()
    log.info(
        "Backfilling %s from now back to %s (%.1f hours)",
        product, cutoff.isoformat(), hours,
    )

    store = TickStore(base_path, exchange="coinbase", product=product, chunk_size=chunk_size)

    stats: dict = {
        "trades_fetched": 0,
        "pages": 0,
        "oldest_ts": None,
        "newest_ts": None,
        "files_written": [],
    }

    async with httpx.AsyncClient(base_url=COINBASE_EXCHANGE_REST, timeout=15.0) as client:
        cursor: int | None = None
        while True:
            page = await fetch_trades_page(
                client, product=product, after_trade_id=cursor, limit=page_limit
            )
            if not page:
                log.info("Empty page returned; stopping.")
                break

            stats["pages"] += 1
            # Pages are returned newest-first within a page.
            # Sort ascending so the parquet store sees monotonic ts.
            page.sort(key=lambda r: int(r["trade_id"]))

            page_oldest_ts = pd.Timestamp(page[0]["time"]).tz_convert("UTC")
            page_newest_ts = pd.Timestamp(page[-1]["time"]).tz_convert("UTC")

            if stats["newest_ts"] is None:
                stats["newest_ts"] = page_newest_ts
            stats["oldest_ts"] = page_oldest_ts

            for raw in page:
                try:
                    trade = _trade_from_payload(raw, product)
                except (KeyError, ValueError) as e:
                    log.warning("Bad trade payload (%s): %r", e, raw)
                    continue
                flushed = store.append(trade)
                if flushed is not None:
                    stats["files_written"].append(str(flushed))
                stats["trades_fetched"] += 1

            log.info(
                "Page %d | %d trades | %s -> %s | total=%d",
                stats["pages"], len(page),
                page_oldest_ts, page_newest_ts,
                stats["trades_fetched"],
            )

            # Stop if we've gone past the cutoff
            if page_oldest_ts.to_pydatetime() <= cutoff:
                log.info("Reached cutoff %s; stopping.", cutoff)
                break

            # Cursor = oldest trade_id on this page (so next page is older still)
            cursor = int(page[0]["trade_id"])
            await asyncio.sleep(polite_delay_s)

    flushed = store.flush()
    if flushed is not None:
        stats["files_written"].append(str(flushed))
    return stats
