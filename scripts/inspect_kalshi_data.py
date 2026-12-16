"""Diagnostic: inspect the Kalshi orderbook recorder's output.

Answers three questions before we build the joint dataset:
1. How much data do we have, covering what time range, across how many markets?
2. What does book population look like - are YES bid/ask actually quoted, or
   are most snapshots empty (which would mean the join produces no signal)?
3. Spot-check a few specific timestamps: can we recover a meaningful YES
   midpoint price from the snapshot tape?
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

console = Console()


def load_all_snapshots(base: Path) -> pd.DataFrame:
    """Read every snapshots_*.parquet under data/kalshi/orderbook/{date}/."""
    files = sorted(base.glob("*/snapshots_*.parquet"))
    if not files:
        return pd.DataFrame()
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df.sort_values("ts").reset_index(drop=True)


def parse_levels(levels_json: str) -> dict[int, float]:
    """JSON string -> {price_cents: contracts}."""
    if not levels_json or levels_json == "{}":
        return {}
    return {int(k): float(v) for k, v in json.loads(levels_json).items()}


def midpoint_cents(yes_levels: dict[int, float], no_levels: dict[int, float]) -> int | None:
    """Compute YES-side midpoint in cents.

    Kalshi convention: NO at price P implies the YES side trades at (100 - P).
    So if you have a YES offer at 60c, that's an ask for YES.
    If you have a NO offer at 40c, that implies somebody's willing to sell
    YES at 60c.

    Best-YES-bid = max price somebody's bidding to buy YES
                 = max(yes_levels.keys())  if any
    Best-YES-ask = min price somebody's offering to sell YES
                 = min(100 - p for p in no_levels.keys())  if any

    If we have both, midpoint = (bid + ask) / 2.
    If only one side, return None (degenerate book).
    """
    if not yes_levels and not no_levels:
        return None
    yes_bid = max(yes_levels.keys()) if yes_levels else None
    yes_ask = (100 - min(no_levels.keys())) if no_levels else None
    if yes_bid is None or yes_ask is None:
        return None
    if yes_bid >= yes_ask:
        # Crossed book - shouldn't happen in real markets but does on demo.
        # Use mid of the cross as a degenerate midpoint.
        return (yes_bid + yes_ask) // 2
    return (yes_bid + yes_ask) // 2


def main() -> None:
    base = Path("data/kalshi/orderbook")
    if not base.exists():
        console.print(f"[red]No data at {base}. Recorder hasn't written anything.[/]")
        return

    console.print(f"[bold]Loading snapshots from {base}...[/]")
    df = load_all_snapshots(base)
    if df.empty:
        console.print("[red]No snapshots files found.[/]")
        return

    console.print(f"\n[bold]Top-level stats:[/]")
    t = Table()
    t.add_column("metric")
    t.add_column("value")
    t.add_row("total snapshot rows", f"{len(df):,}")
    t.add_row("unique markets", f"{df['market_ticker'].nunique():,}")
    t.add_row("time range", f"{df['ts'].min()}  ->  {df['ts'].max()}")
    t.add_row("span (hours)", f"{(df['ts'].max() - df['ts'].min()).total_seconds()/3600:.2f}")
    console.print(t)

    # Population analysis
    console.print(f"\n[bold]Book population:[/]")
    df["yes_levels"] = df["yes_levels_json"].apply(parse_levels)
    df["no_levels"] = df["no_levels_json"].apply(parse_levels)
    df["yes_count"] = df["yes_levels"].apply(len)
    df["no_count"] = df["no_levels"].apply(len)
    df["both_sides"] = (df["yes_count"] > 0) & (df["no_count"] > 0)
    df["mid"] = df.apply(lambda r: midpoint_cents(r["yes_levels"], r["no_levels"]), axis=1)

    pop = Table()
    pop.add_column("metric")
    pop.add_column("count")
    pop.add_column("% of total")
    n = len(df)
    yes_only = ((df["yes_count"] > 0) & (df["no_count"] == 0)).sum()
    no_only = ((df["no_count"] > 0) & (df["yes_count"] == 0)).sum()
    both = df["both_sides"].sum()
    empty = ((df["yes_count"] == 0) & (df["no_count"] == 0)).sum()
    has_mid = df["mid"].notna().sum()
    pop.add_row("snapshots with both YES + NO", f"{both:,}", f"{100*both/n:.1f}%")
    pop.add_row("snapshots YES only", f"{yes_only:,}", f"{100*yes_only/n:.1f}%")
    pop.add_row("snapshots NO only", f"{no_only:,}", f"{100*no_only/n:.1f}%")
    pop.add_row("snapshots empty", f"{empty:,}", f"{100*empty/n:.1f}%")
    pop.add_row("snapshots with computable midpoint", f"{has_mid:,}", f"{100*has_mid/n:.1f}%")
    console.print(pop)

    # Per-market summary (top 10 by row count)
    console.print(f"\n[bold]Top 10 markets by snapshot count:[/]")
    by_market = (
        df.groupby("market_ticker")
        .agg(
            n_snapshots=("ts", "count"),
            both_sides=("both_sides", "sum"),
            avg_yes_levels=("yes_count", "mean"),
            avg_no_levels=("no_count", "mean"),
        )
        .sort_values("n_snapshots", ascending=False)
        .head(10)
    )
    mtab = Table()
    mtab.add_column("ticker")
    mtab.add_column("n")
    mtab.add_column("both-sided")
    mtab.add_column("avg yes lvls")
    mtab.add_column("avg no lvls")
    for ticker, row in by_market.iterrows():
        mtab.add_row(
            ticker,
            f"{int(row['n_snapshots']):,}",
            f"{int(row['both_sides'])}",
            f"{row['avg_yes_levels']:.2f}",
            f"{row['avg_no_levels']:.2f}",
        )
    console.print(mtab)

    # Sample 5 timestamps with full books to verify midpoint extraction
    console.print(f"\n[bold]Sample of 5 snapshots with both sides quoted:[/]")
    full = df[df["both_sides"]].sample(n=min(5, df["both_sides"].sum()), random_state=42)
    samp = Table()
    samp.add_column("ts (UTC)")
    samp.add_column("market")
    samp.add_column("YES levels (cents -> ct)")
    samp.add_column("NO levels (cents -> ct)")
    samp.add_column("YES mid")
    for _, r in full.iterrows():
        yes_str = ", ".join(f"{p}->{int(s)}" for p, s in sorted(r["yes_levels"].items())[:3])
        no_str = ", ".join(f"{p}->{int(s)}" for p, s in sorted(r["no_levels"].items())[:3])
        samp.add_row(
            r["ts"].strftime("%H:%M:%S"),
            r["market_ticker"][-15:],
            yes_str,
            no_str,
            f"{r['mid']}c" if r["mid"] is not None else "-",
        )
    console.print(samp)

    console.print(f"\n[dim]If 'snapshots with computable midpoint' is high (>30%), "
                  f"we can build the joint dataset. If it's low (<10%), demo books "
                  f"are too sparse and we need a different approach.[/]")


if __name__ == "__main__":
    main()
