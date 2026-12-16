"""Sweep mean-reversion and momentum-CUSUM parameters with purged k-fold CV.

Usage:
    python -m scripts.parameter_sweep --hours 24

Output: a table per strategy, sorted by CV mean hit rate. Identifies
parameter combos that are both high-mean and low-variance across folds -
the robust ones, not the overfit ones.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from src.backtest.parameter_sweep import (
    SweepResult,
    sweep_mean_reversion,
    sweep_momentum_cusum,
)
from src.data.bars import dollar_bars
from src.data.tick_store import TickStore

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-path", type=Path, default=Path("data"))
    p.add_argument("--hours", type=float, default=24.0)
    p.add_argument("--dollar-threshold", type=float, default=50_000.0)
    p.add_argument("--horizon-min", type=int, default=15)
    p.add_argument("--folds", type=int, default=5)
    return p.parse_args()


def _print_table(results: list[SweepResult], title: str, top_n: int = 15) -> None:
    # Sort by CV mean hit rate descending, NaN last.
    valid = [r for r in results if r.cv_mean_hit_rate is not None]
    valid.sort(key=lambda r: r.cv_mean_hit_rate, reverse=True)

    t = Table(title=title)
    for col in ("params", "n", "overall HR", "CV mean", "CV std",
                "CV min", "CV max", "p-value"):
        t.add_column(col)

    for r in valid[:top_n]:
        params = ", ".join(f"{k}={v}" for k, v in r.params.items())
        t.add_row(
            params,
            str(r.n_signals),
            f"{r.overall_hit_rate:.3f}" if r.overall_hit_rate is not None else "-",
            f"{r.cv_mean_hit_rate:.3f}",
            f"{r.cv_std_hit_rate:.3f}" if r.cv_std_hit_rate is not None else "-",
            f"{r.cv_min_hit_rate:.3f}" if r.cv_min_hit_rate is not None else "-",
            f"{r.cv_max_hit_rate:.3f}" if r.cv_max_hit_rate is not None else "-",
            f"{r.pvalue_vs_50:.3f}" if r.pvalue_vs_50 is not None else "-",
        )
    console.print(t)


def main() -> None:
    args = parse_args()
    store = TickStore(args.base_path, exchange="coinbase", product="BTC-USD")
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=args.hours)

    ticks = store.read_range(start, end)
    if ticks.empty:
        console.print("[red]No tick data in window. Run backfill first.[/]")
        return
    ticks = ticks.sort_values("ts").reset_index(drop=True)
    console.print(
        f"[cyan]Loaded {len(ticks):,} ticks  ({ticks['ts'].min()} -> {ticks['ts'].max()})[/]"
    )

    bars = dollar_bars(ticks, args.dollar_threshold)
    console.print(f"[cyan]Built {len(bars)} dollar bars at ${args.dollar_threshold:,.0f}.[/]\n")

    if bars.empty:
        return

    console.print("[bold]Mean reversion sweep:[/]")
    mr_results = sweep_mean_reversion(
        bars, horizon_minutes=args.horizon_min, n_folds=args.folds,
    )
    _print_table(mr_results, "Mean reversion (sorted by CV mean hit rate)")

    console.print()
    console.print("[bold]Momentum CUSUM sweep:[/]")
    mom_results = sweep_momentum_cusum(
        bars, horizon_minutes=args.horizon_min, n_folds=args.folds,
    )
    _print_table(mom_results, "Momentum CUSUM (sorted by CV mean hit rate)")

    console.print(
        "\n[dim]Robust = high CV mean AND low CV std. A high mean with high std "
        "(>0.05) means the result is regime-dependent; one fold lucky, others not.[/]"
    )


if __name__ == "__main__":
    main()
