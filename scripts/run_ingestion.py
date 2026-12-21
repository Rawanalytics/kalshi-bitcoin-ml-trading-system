"""Live BTC tick ingestion + bar aggregation.

Run with:  python -m scripts.run_ingestion

What it does:
    1. Connects to Coinbase Advanced Trade WebSocket, subscribes to BTC-USD trades.
    2. Writes every tick to data/coinbase/BTC-USD/{date}/{seq}.parquet (chunks of 10K ticks).
    3. Runs both a streaming dollar bar builder (default $50K/bar) and a
       dollar imbalance bar builder over the same tick stream.
    4. Logs every closed bar, plus periodic stats (ticks/sec, last price, etc.).

Stop with Ctrl-C - the in-memory tick buffer flushes cleanly on shutdown.

Designed to run as a long-lived process. Auto-reconnects on WS disconnect.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.table import Table

from src.data.bar_aggregator import (
    StreamingDollarBarBuilder,
    StreamingDollarImbalanceBarBuilder,
)
from src.data.coinbase_ws import CoinbaseWS
from src.data.tick_store import TickStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("ingestion")
console = Console()


async def run(
    *,
    base_path: Path,
    dollar_threshold: float,
    chunk_size: int,
    show_table: bool,
) -> None:
    store = TickStore(base_path, exchange="coinbase", product="BTC-USD", chunk_size=chunk_size)
    dbar = StreamingDollarBarBuilder(threshold=dollar_threshold)
    dib = StreamingDollarImbalanceBarBuilder()

    stats = {
        "ticks_seen": 0,
        "ticks_buffered": 0,
        "dbars": 0,
        "dibs": 0,
        "last_price": float("nan"),
        "last_ts": None,
    }

    def shutdown(*_a: object) -> None:
        log.info("Shutdown signal received, flushing tick buffer...")
        store.flush()
        log.info("Flushed. Stats: %s", stats)
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    ws = CoinbaseWS(products=["BTC-USD"])
    log.info("Starting ingestion -> %s", store._root)
    log.info("Dollar bar threshold = $%s; tick chunk size = %d", f"{dollar_threshold:,.0f}", chunk_size)

    try:
        async for trade in ws.stream_with_reconnect():
            stats["ticks_seen"] += 1
            stats["last_price"] = trade.price
            stats["last_ts"] = trade.ts

            flushed = store.append(trade)
            if flushed is not None:
                stats["ticks_buffered"] = 0
            else:
                stats["ticks_buffered"] += 1

            bar = dbar.on_tick(trade.ts, trade.price, trade.size, trade.side)
            if bar is not None:
                stats["dbars"] += 1
                log.info(
                    "[DBAR %d] %s -> %s | O=%.2f H=%.2f L=%.2f C=%.2f | $%.0f | n=%d",
                    stats["dbars"],
                    bar.open_ts,
                    bar.close_ts,
                    bar.open,
                    bar.high,
                    bar.low,
                    bar.close,
                    bar.dollar_volume,
                    bar.n_ticks,
                )

            dib_bar = dib.on_tick(trade.ts, trade.price, trade.size, trade.side)
            if dib_bar is not None:
                stats["dibs"] += 1
                log.info(
                    "[DIB %d] %s -> %s | C=%.2f | signed=$%.0f | n=%d",
                    stats["dibs"],
                    dib_bar.open_ts,
                    dib_bar.close_ts,
                    dib_bar.close,
                    dib_bar.signed_dollar_flow,
                    dib_bar.n_ticks,
                )

            if stats["ticks_seen"] % 200 == 0:
                console.print(
                    f"[dim]ticks={stats['ticks_seen']} | "
                    f"dbars={stats['dbars']} | dibs={stats['dibs']} | "
                    f"last={stats['last_price']:.2f}[/]"
                )
    finally:
        store.flush()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base-path",
        type=Path,
        default=Path("data"),
        help="Root folder for parquet tick storage (default: ./data).",
    )
    p.add_argument(
        "--dollar-threshold",
        type=float,
        default=50_000.0,
        help="Dollar volume per dollar bar (default: $50,000).",
    )
    p.add_argument(
        "--chunk-size",
        type=int,
        default=10_000,
        help="Ticks per parquet chunk file (default: 10,000).",
    )
    p.add_argument(
        "--no-table",
        action="store_true",
        help="Suppress the live-updating stats table.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(
        run(
            base_path=args.base_path,
            dollar_threshold=args.dollar_threshold,
            chunk_size=args.chunk_size,
            show_table=not args.no_table,
        )
    )
