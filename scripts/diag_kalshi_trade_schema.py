"""Show raw schema of Kalshi /markets/trades response."""

from __future__ import annotations

import asyncio
import json

import httpx
from rich.console import Console

console = Console()
KALSHI_PROD_BASE = "https://api.elections.kalshi.com/trade-api/v2"


async def main() -> None:
    async with httpx.AsyncClient(timeout=10.0) as client:
        # Pick a market we know has trades
        ticker = "KXBTC15M-26APR300845-45"
        resp = await client.get(
            f"{KALSHI_PROD_BASE}/markets/trades",
            params={"ticker": ticker, "limit": 5},
        )
        console.print(f"HTTP {resp.status_code}")
        body = resp.json()
        console.print(f"\n[bold]Top-level keys:[/] {list(body.keys())}")
        trades = body.get("trades", [])
        console.print(f"\n[bold]Number of trades returned:[/] {len(trades)}")
        if trades:
            console.print(f"\n[bold]First trade (raw JSON):[/]")
            console.print(json.dumps(trades[0], indent=2))
            console.print(f"\n[bold]All keys in first trade:[/] {list(trades[0].keys())}")


if __name__ == "__main__":
    asyncio.run(main())
