"""Diagnostic: probe candidate Kalshi prod endpoints to find one that works."""

from __future__ import annotations

import asyncio
import httpx
from rich.console import Console

console = Console()

BASE_URLS = [
    "https://api.elections.kalshi.com/trade-api/v2",
    "https://api.kalshi.com/trade-api/v2",
    "https://trading-api.kalshi.com/trade-api/v2",
    "https://demo-api.kalshi.co/trade-api/v2",  # known good for shape comparison
]


async def probe(client: httpx.AsyncClient, base: str) -> dict:
    """Test a base URL with three increasingly specific calls."""
    out: dict = {"base": base}

    # 1. List a few KXBTC15M markets - confirms base + auth requirements
    try:
        resp = await client.get(f"{base}/markets",
                                params={"limit": 3, "series_ticker": "KXBTC15M"})
        out["markets_status"] = resp.status_code
        if resp.status_code == 200:
            markets = resp.json().get("markets", [])
            out["markets_count"] = len(markets)
            if markets:
                out["sample_ticker"] = markets[0].get("ticker")
                out["sample_status"] = markets[0].get("status")
        else:
            out["markets_body"] = resp.text[:200]
    except Exception as e:
        out["markets_err"] = repr(e)

    # 2. If we found a ticker, try its candlesticks via /series path
    sample = out.get("sample_ticker")
    if sample:
        for path_template in [
            "/series/KXBTC15M/markets/{t}/candlesticks",
            "/markets/{t}/candlesticks",
        ]:
            url = f"{base}{path_template.format(t=sample)}"
            try:
                # span the last hour for the test
                import time
                now = int(time.time())
                resp = await client.get(url, params={
                    "start_ts": now - 3600,
                    "end_ts": now,
                    "period_interval": 1,
                })
                out[f"candles@{path_template}"] = resp.status_code
                if resp.status_code == 200:
                    body = resp.json()
                    out["candles_n"] = len(body.get("candlesticks", []))
                    break
                else:
                    out[f"candles_body@{path_template}"] = resp.text[:150]
            except Exception as e:
                out[f"candles_err@{path_template}"] = repr(e)

    return out


async def main() -> None:
    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        results = await asyncio.gather(*(probe(client, b) for b in BASE_URLS))

    for r in results:
        console.print()
        console.print(f"[bold]{r['base']}[/]")
        for k, v in r.items():
            if k == "base":
                continue
            console.print(f"  {k}: {v}")


if __name__ == "__main__":
    asyncio.run(main())
