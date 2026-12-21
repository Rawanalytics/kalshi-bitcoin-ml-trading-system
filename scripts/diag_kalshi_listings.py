"""Diagnostic: list FINALIZED KXBTC15M markets on prod and pull candles for one.

Goal: confirm the actual ticker format Kalshi prod uses for past markets,
and verify the candles endpoint returns non-empty data when given the
market's actual trading window.
"""

from __future__ import annotations

import asyncio

import httpx
from rich.console import Console

console = Console()

BASE = "https://api.elections.kalshi.com/trade-api/v2"


async def main() -> None:
    async with httpx.AsyncClient(timeout=15.0) as client:
        # Try several status filter values - Kalshi has used 'settled', 'finalized', 'closed'
        for status_filter in ["settled", "finalized", "closed", "expired"]:
            console.print(f"\n[bold]Listing KXBTC15M with status={status_filter!r}...[/]")
            resp = await client.get(
                f"{BASE}/markets",
                params={"series_ticker": "KXBTC15M", "status": status_filter, "limit": 5},
            )
            console.print(f"  HTTP {resp.status_code}")
            if resp.status_code != 200:
                console.print(f"  body: {resp.text[:200]}")
                continue
            markets = resp.json().get("markets", [])
            console.print(f"  found {len(markets)} markets")
            for m in markets[:3]:
                console.print(
                    f"    ticker={m.get('ticker')}  "
                    f"status={m.get('status')}  "
                    f"open={m.get('open_time')}  "
                    f"close={m.get('close_time')}  "
                    f"strike={m.get('floor_strike') or m.get('cap_strike')}"
                )
            if markets:
                # Pull candles for the first one over its actual lifetime
                m = markets[0]
                ticker = m.get("ticker")
                # Parse open/close from the market record
                open_time = m.get("open_time")
                close_time = m.get("close_time")
                if open_time and close_time:
                    import pandas as pd
                    open_ts = int(pd.Timestamp(open_time).timestamp())
                    close_ts = int(pd.Timestamp(close_time).timestamp())
                    console.print(f"\n  Fetching candles for {ticker} from {open_time} to {close_time}")
                    cresp = await client.get(
                        f"{BASE}/series/KXBTC15M/markets/{ticker}/candlesticks",
                        params={
                            "start_ts": open_ts - 60,
                            "end_ts": close_ts + 60,
                            "period_interval": 1,
                        },
                    )
                    console.print(f"  candles HTTP {cresp.status_code}")
                    if cresp.status_code == 200:
                        candles = cresp.json().get("candlesticks", [])
                        console.print(f"  candle count: {len(candles)}")
                        if candles:
                            console.print(f"  first candle: {candles[0]}")
                            console.print(f"  last candle:  {candles[-1]}")
                    else:
                        console.print(f"  body: {cresp.text[:300]}")
                break  # we only need the first working status filter


if __name__ == "__main__":
    asyncio.run(main())
