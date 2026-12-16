#!/usr/bin/env python3
"""Print the current LIVE Kalshi balance (prod).

Run inside B's container:
    docker compose exec -T v12-engine python3 scripts/check_balance.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.kalshi_client.config import load_config
from src.kalshi_client.rest import KalshiREST


async def main() -> None:
    async with KalshiREST(load_config("prod")) as api:
        b = await api.get_balance()
        cents = int(b.get("balance", 0))
        print(f"LIVE Kalshi balance: ${cents / 100:,.2f}")
        print(f"raw response: {b}")


asyncio.run(main())
