"""Print performance statistics for paper-trading strategies.

Usage:
    python -m scripts.show_stats                 # all strategies
    python -m scripts.show_stats --strategy momentum_cusum
    python -m scripts.show_stats --settlements settlements.csv

Settlements are not yet auto-detected from Kalshi; supply them manually
as a CSV with columns market_ticker,settled_yes (true/false). For now
we synthesize a settlements file from any open positions whose market
expiration time has passed, but those are unreliable until we wire up
real settlement event detection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from src.backtest.statistics import compute_stats, load_fills

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, default=Path("data/paper_trade.sqlite"))
    p.add_argument("--strategy", default=None)
    p.add_argument(
        "--settlements",
        type=Path,
        default=None,
        help="Optional CSV with columns market_ticker,settled_yes.",
    )
    p.add_argument("--n-trials", type=int, default=3,
                   help="Number of strategies tested (for deflated Sharpe).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.db.exists():
        console.print(f"[yellow]No trade log at {args.db} yet - run paper trading first.[/]")
        return

    if args.settlements and args.settlements.exists():
        settlements = pd.read_csv(args.settlements)
        if "settled_yes" in settlements.columns:
            settlements["settled_yes"] = settlements["settled_yes"].astype(bool)
    else:
        settlements = pd.DataFrame(columns=["market_ticker", "settled_yes"])
        console.print(
            "[dim]No --settlements file provided. Stats will show fills + fees but "
            "realized PnL / hit-rate / Sharpe require known outcomes.[/]"
        )

    fills = load_fills(args.db, strategy=args.strategy)
    if fills.empty:
        console.print(f"[yellow]No fills found in {args.db}"
                      + (f" for strategy={args.strategy}" if args.strategy else "")
                      + ".[/]")
        return

    strategies = sorted(fills["strategy"].unique()) if args.strategy is None else [args.strategy]

    t = Table(title="Strategy performance")
    for col in (
        "strategy", "fills", "trades", "contracts", "fees(c)",
        "realized(c)", "hit-rate", "Sharpe", "PSR", "DSR", "max-DD(c)",
    ):
        t.add_column(col)

    for s in strategies:
        sub = fills[fills["strategy"] == s]
        stats = compute_stats(sub, settlements, strategy=s, n_trials=args.n_trials)
        t.add_row(
            stats.strategy,
            str(stats.n_fills),
            str(stats.n_trades),
            str(stats.total_contracts),
            f"{stats.total_fees_cents}",
            f"{stats.realized_pnl_cents}",
            f"{stats.hit_rate:.3f}" if stats.hit_rate is not None else "-",
            f"{stats.sharpe:.2f}" if stats.sharpe is not None else "-",
            f"{stats.psr:.3f}" if stats.psr is not None else "-",
            f"{stats.deflated_sharpe:.3f}" if stats.deflated_sharpe is not None else "-",
            f"{stats.max_drawdown_cents}",
        )
    console.print(t)


if __name__ == "__main__":
    main()
