"""Print recent dollar bars built from stored tick data.

Run with:
    python -m scripts.show_bars               # last 20 dollar bars
    python -m scripts.show_bars --n 50        # last 50
    python -m scripts.show_bars --threshold 25000  # different bar size

Reads ticks from data/coinbase/BTC-USD/, applies dollar_bars batch builder,
and prints the latest N bars in a table. Useful for verifying the ingestion
pipeline ran correctly without committing to a long-lived process.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from src.data.bars import dollar_bars
from src.data.tick_store import TickStore

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-path", type=Path, default=Path("data"))
    p.add_argument("--n", type=int, default=20, help="Number of recent bars to show.")
    p.add_argument("--threshold", type=float, default=50_000.0)
    p.add_argument(
        "--last-hours",
        type=float,
        default=2.0,
        help="Read ticks from the last N hours (default: 2).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = TickStore(args.base_path, exchange="coinbase", product="BTC-USD")

    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=args.last_hours)
    ticks = store.read_range(start, end)

    if ticks.empty:
        console.print("[yellow]No ticks in the requested window.[/]")
        console.print(f"  Looked under: {store._root}")
        console.print(f"  Window: {start.isoformat()} -> {end.isoformat()}")
        return

    # Defensive sort: stored ticks may not be globally monotonic if older runs
    # captured them out of order, or if multiple symbols share a chunk.
    ticks = ticks.sort_values("ts").reset_index(drop=True)

    console.print(
        f"[cyan]Loaded {len(ticks):,} ticks from "
        f"{ticks['ts'].min()} -> {ticks['ts'].max()}[/]"
    )

    bars = dollar_bars(ticks, args.threshold)
    console.print(
        f"[cyan]Built {len(bars)} dollar bars at $${args.threshold:,.0f} threshold.[/]"
    )

    if bars.empty:
        console.print("[yellow]No bars closed in this window (try a longer --last-hours).[/]")
        return

    last = bars.tail(args.n)
    t = Table()
    for col in ("close_ts", "open", "high", "low", "close", "volume", "dollar_volume", "n_ticks"):
        t.add_column(col)
    for _, row in last.iterrows():
        t.add_row(
            str(row["close_ts"]),
            f"{row['open']:.2f}",
            f"{row['high']:.2f}",
            f"{row['low']:.2f}",
            f"{row['close']:.2f}",
            f"{row['volume']:.4f}",
            f"${row['dollar_volume']:,.0f}",
            f"{int(row['n_ticks'])}",
        )
    console.print(t)


if __name__ == "__main__":
    main()
