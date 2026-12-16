"""One-shot diagnostic: hit Kalshi's get_markets endpoint and dump the response shape.

The recorder's _refresh_subscriptions silently fails to subscribe - it parses
m.get("ticker") on each market entry but the field may have been renamed.
This script prints the raw response so we can see exactly what fields each
market entry has.
"""

import asyncio
import json
from src.kalshi_client import KalshiREST, load_config


async def main():
    cfg = load_config()
    print(f"Env: {cfg.env}")
    print(f"REST base: {cfg.rest_base_url}")
    print()
    async with KalshiREST(cfg) as api:
        resp = await api.get_markets(
            series_ticker="KXBTC15M", status="open", limit=50
        )
    print(f"Response top-level keys: {list(resp.keys())}")
    print()
    markets = resp.get("markets") or []
    print(f"Number of markets returned: {len(markets)}")
    print()
    if markets:
        print(f"=== First market entry, all fields ===")
        for k, v in markets[0].items():
            v_str = str(v)
            if len(v_str) > 80:
                v_str = v_str[:80] + "..."
            print(f"  {k}: {v_str}")
        print()
        # What the recorder code uses:
        ticker = markets[0].get("ticker")
        market_ticker = markets[0].get("market_ticker")
        print(f"markets[0].get('ticker'):        {ticker!r}")
        print(f"markets[0].get('market_ticker'): {market_ticker!r}")


if __name__ == "__main__":
    asyncio.run(main())
