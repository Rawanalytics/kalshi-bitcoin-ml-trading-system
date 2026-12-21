"""Backfill historical BTC-USD trades from Coinbase Exchange into parquet.

Usage:
    python -m scripts.backfill_coinbase --hours 2
    python -m scripts.backfill_coinbase --hours 24 --product BTC-USD

Writes into the same data/coinbase/BTC-USD/{date}/ parquet layout as live
ingestion, so historical and live data are interchangeable for backtests.

Caveat: Coinbase's public /trades endpoint pages backward by trade_id. At
typical BTC trade rates this is roughly 1,000 trades per page and ~30s-2min
of wall-clock time covered per page. So `--hours 24` will make a few hundred
HTTP requests at ~5/sec - about a minute or two of runtime.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from rich.console import Console

from src.data.coinbase_backfill import backfill_to_tick_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("backfill")
console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hours", type=float, default=2.0,
                   help="How far back to fetch (default: 2 hours).")
    p.add_argument("--product", default="BTC-USD",
                   help="Coinbase product ID (default: BTC-USD).")
    p.add_argument("--base-path", type=Path, default=Path("data"),
                   help="Tick store root (default: ./data).")
    p.add_argument("--chunk-size", type=int, default=10_000)
    return p.parse_args()


async def main() -> None:
    args = parse_args()
    stats = await backfill_to_tick_store(
        base_path=args.base_path,
        product=args.product,
        hours=args.hours,
        chunk_size=args.chunk_size,
    )
    console.print()
    console.print(f"[bold green]Backfill complete[/]")
    console.print(f"  Trades fetched : {stats['trades_fetched']:,}")
    console.print(f"  Pages          : {stats['pages']}")
    console.print(f"  Time range     : {stats['oldest_ts']}  ->  {stats['newest_ts']}")
    console.print(f"  Files written  : {len(stats['files_written'])}")


if __name__ == "__main__":
    asyncio.run(main())
