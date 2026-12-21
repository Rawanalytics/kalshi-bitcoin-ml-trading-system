"""Run the Kalshi orderbook recorder.

Usage:
    python -m scripts.run_recorder

Connects to Kalshi demo (or prod, via .env), subscribes to every open
KXBTC15M market, and continuously logs orderbook events + periodic snapshots
to data/kalshi/orderbook/{date}/.

Stop with Ctrl-C - flushes buffers cleanly. Designed to run for hours/days.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
from pathlib import Path

from src.kalshi_client.recorder import KalshiOrderbookRecorder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("recorder")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-path", type=Path, default=Path("data"),
                   help="Root data folder (default: ./data).")
    p.add_argument("--series", default="KXBTC15M",
                   help="Series ticker filter (default: KXBTC15M).")
    p.add_argument("--snapshot-interval", type=float, default=10.0,
                   help="Seconds between full-state snapshots (default: 10).")
    p.add_argument("--discovery-interval", type=float, default=60.0,
                   help="Seconds between new-market discovery polls (default: 60).")
    p.add_argument("--chunk-size", type=int, default=5_000,
                   help="Parquet chunk size for the deltas file (default: 5000).")
    return p.parse_args()


async def main() -> None:
    args = parse_args()
    recorder = KalshiOrderbookRecorder(
        base_path=args.base_path,
        series_ticker=args.series,
        snapshot_interval_s=args.snapshot_interval,
        discovery_interval_s=args.discovery_interval,
        chunk_size=args.chunk_size,
    )

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, recorder.stop)

    await recorder.run()


if __name__ == "__main__":
    asyncio.run(main())
