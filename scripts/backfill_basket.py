"""Parallel backfill of crypto basket from Coinbase Exchange public API.

For PCA stat-arb we need ETH, SOL, BNB, XRP alongside the BTC ticks we already
have. This script backfills all four in parallel, ~10-15 min wall-clock for 72h.

BNB is not on Coinbase Exchange - Binance ecosystem token, gets traded on Coinbase
Advanced. We use BNB-USD which exists on Coinbase Advanced; if it 404s, we fall
back to omitting it. SOL/ETH/XRP are universally available.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from rich.console import Console

from src.data.coinbase_backfill import backfill_to_tick_store

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("basket")
console = Console()

PRODUCTS = ["ETH-USD", "SOL-USD", "XRP-USD", "BNB-USD"]


async def backfill_one(product: str, hours: float, base_path: Path) -> tuple[str, dict | str]:
    try:
        stats = await backfill_to_tick_store(
            base_path=base_path, product=product, hours=hours, chunk_size=10_000
        )
        return product, stats
    except Exception as e:
        return product, f"FAILED: {e}"


async def main(hours: float) -> None:
    base = Path("data")
    log.info("Backfilling %d products in parallel for %.1f hours...", len(PRODUCTS), hours)

    results = await asyncio.gather(
        *(backfill_one(p, hours, base) for p in PRODUCTS),
        return_exceptions=False,
    )

    console.print()
    console.print("[bold green]Basket backfill complete[/]")
    for product, stats in results:
        if isinstance(stats, str):
            console.print(f"  {product}: [red]{stats}[/]")
        else:
            console.print(
                f"  {product}: {stats['trades_fetched']:,} trades, "
                f"{stats['pages']} pages, "
                f"{len(stats['files_written'])} files"
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hours", type=float, default=72.0)
    args = ap.parse_args()
    asyncio.run(main(hours=args.hours))
