"""End-to-end smoke test against the Kalshi demo environment.

Run with:  python -m scripts.smoke_test

What this proves:
    1. The credentials load correctly.
    2. RSA-PSS signing is accepted by Kalshi (auth roundtrip).
    3. We can fetch markets and orderbook.
    4. WebSocket subscription works.

This does NOT place any orders. It is read-only.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from rich.console import Console
from rich.table import Table

from src.kalshi_client import KalshiREST, load_config
from src.kalshi_client.websocket import KalshiWebSocket

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
console = Console()


async def main() -> None:
    cfg = load_config()  # picks up KALSHI_ENV from .env, defaults to 'demo'
    console.print(f"[bold cyan]Kalshi smoke test[/] (env={cfg.env})")
    console.print(f"  REST base: {cfg.rest_base_url}")
    console.print(f"  WS  url  : {cfg.ws_url}")
    console.print(f"  Key ID   : {cfg.api_key_id[:8]}...")

    async with KalshiREST(cfg) as api:
        # 1. Balance
        bal = await api.get_balance()
        console.print(f"\n[bold green]OK[/] /portfolio/balance OK -> {bal}")

        # 2. List the next few KXBTC15M markets
        markets = await api.get_markets(series_ticker="KXBTC15M", status="open", limit=5)
        rows = markets.get("markets", []) if isinstance(markets, dict) else []
        console.print(f"\n[bold green]OK[/] Found {len(rows)} open KXBTC15M markets:")
        if rows:
            t = Table()
            for c in ("ticker", "title", "yes_bid", "yes_ask", "expiration_time"):
                t.add_column(c)
            for m in rows:
                t.add_row(
                    str(m.get("ticker", "")),
                    str(m.get("title", ""))[:40],
                    str(m.get("yes_bid", "")),
                    str(m.get("yes_ask", "")),
                    str(m.get("expiration_time", "")),
                )
            console.print(t)

        # 3. Orderbook for the first one
        if rows:
            ticker = rows[0]["ticker"]
            ob = await api.get_orderbook(ticker, depth=5)
            console.print(f"\n[bold green]OK[/] /markets/{ticker}/orderbook OK")
            console.print(ob)

    # 4. WebSocket: stream orderbook deltas for 30s
    if rows:
        ticker = rows[0]["ticker"]
        console.print(f"\n[bold cyan]Subscribing to orderbook_delta for {ticker} (30s)...[/]")
        ws = KalshiWebSocket(cfg)
        await ws.connect()
        try:
            await ws.subscribe(["orderbook_delta"], market_tickers=[ticker])
            count = 0
            try:
                async with asyncio.timeout(30):
                    async for msg in ws:
                        count += 1
                        if count <= 5:
                            console.print(f"  WS msg #{count}: {msg}")
            except TimeoutError:
                pass
            console.print(f"[bold green]OK[/] Received {count} WS messages in 30s")
        finally:
            await ws.close()

    console.print(f"\n[bold green]Smoke test complete at {datetime.now(timezone.utc).isoformat()}[/]")


if __name__ == "__main__":
    asyncio.run(main())
