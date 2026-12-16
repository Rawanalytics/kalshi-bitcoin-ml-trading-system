"""Directional-accuracy backtest of v1 strategies on stored Coinbase tick data.

Usage:
    python -m scripts.backtest_directional --hours 2

Reads stored ticks, builds dollar bars, runs each strategy's directional
signal, and reports hit rate vs the 50/50 null with 95% CI. This is the
'is there ANY signal' question - necessary but not sufficient for monetization.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from src.backtest.directional import (
    DirectionalResult,
    evaluate,
    mean_reversion_signal,
    momentum_cusum_signal,
    random_signal,
)
from src.data.bars import dollar_bars
from src.data.tick_store import TickStore

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-path", type=Path, default=Path("data"))
    p.add_argument("--hours", type=float, default=2.0)
    p.add_argument("--dollar-threshold", type=float, default=50_000.0)
    p.add_argument("--horizon-min", type=int, default=15,
                   help="Forecast horizon in minutes (Kalshi uses 15).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store = TickStore(args.base_path, exchange="coinbase", product="BTC-USD")
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=args.hours)

    ticks = store.read_range(start, end)
    if ticks.empty:
        console.print(f"[red]No ticks in {start} -> {end}. Run `scripts.backfill_coinbase` first.[/]")
        return
    ticks = ticks.sort_values("ts").reset_index(drop=True)
    console.print(f"[cyan]Loaded {len(ticks):,} ticks ({ticks['ts'].min()} -> {ticks['ts'].max()})[/]")

    bars = dollar_bars(ticks, args.dollar_threshold)
    console.print(f"[cyan]Built {len(bars)} dollar bars at $${args.dollar_threshold:,.0f}[/]")
    if bars.empty:
        return

    closes = bars.set_index("close_ts")["close"]

    signals = {
        "random": random_signal(closes, seed=42),
        "momentum_cusum (h=0.001)": momentum_cusum_signal(closes, h=0.001),
        "momentum_cusum (h=0.0005)": momentum_cusum_signal(closes, h=0.0005),
        "mean_reversion (k=1.5)": mean_reversion_signal(closes, window=20, k_sigma=1.5),
        "mean_reversion (k=2.0)": mean_reversion_signal(closes, window=20, k_sigma=2.0),
    }

    t = Table(title=f"Directional accuracy backtest ({args.horizon_min}-min horizon)")
    for col in ("strategy", "signals", "wins", "losses", "ties", "hit-rate", "95% CI",
                "mean ret (bps)", "Sharpe", "p-value"):
        t.add_column(col)

    for name, sig in signals.items():
        result = evaluate(bars, sig, horizon_minutes=args.horizon_min, strategy=name)
        t.add_row(
            result.strategy,
            str(result.n_signals),
            str(result.n_wins),
            str(result.n_losses),
            str(result.n_ties),
            f"{result.hit_rate:.3f}" if result.hit_rate is not None else "-",
            (f"[{result.hit_rate_ci_low:.3f}, {result.hit_rate_ci_high:.3f}]"
                if result.hit_rate is not None else "-"),
            f"{result.mean_return_bps:+.2f}",
            f"{result.sharpe_of_returns:+.2f}" if result.sharpe_of_returns is not None else "-",
            f"{result.pvalue_vs_50_50:.3f}" if result.pvalue_vs_50_50 is not None else "-",
        )
    console.print(t)
    console.print("[dim]Note: hit-rate excludes ties. Sharpe annualized factor is sqrt(n_signals), "
                  "not annualized - treat as relative across rows. Hit rate >> 0.5 with low p-value = signal.[/]")


if __name__ == "__main__":
    main()
