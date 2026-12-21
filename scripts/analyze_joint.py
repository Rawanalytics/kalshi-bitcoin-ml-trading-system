"""Analyze the joint dataset to verify the surprising 31% hit rate result.

Three checks:
1. Settlement-detection sanity: distribution of final_yes_close (should be bimodal at 0 and 100)
2. Flipped-signal hit rate: if data is right, momentum interpretation should hit ~69%
3. Edge over Kalshi's implied probability: the actual monetizable comparison
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

console = Console()


def main() -> None:
    df = pd.read_parquet("data/joint_dataset.parquet")
    console.print(f"[bold]Loaded {len(df):,} joined signal events[/]\n")

    # 1. Settlement-detection sanity
    console.print("[bold]Final yes_close distribution (should be bimodal at 0 and 100):[/]")
    bins = pd.cut(df["final_yes_close"], bins=[-1, 5, 25, 50, 75, 95, 101], include_lowest=True)
    binned = df.groupby(bins, observed=True).size()
    t = Table()
    t.add_column("yes_close range")
    t.add_column("count")
    t.add_column("% of total")
    n = len(df)
    for rng, count in binned.items():
        t.add_row(str(rng), f"{count:,}", f"{100*count/n:.1f}%")
    console.print(t)
    bimodality = (
        ((df["final_yes_close"] <= 5) | (df["final_yes_close"] >= 95)).sum() / n
    )
    console.print(f"  fraction at extremes (<=5 or >=95): {bimodality:.1%}\n")

    # 2. Original vs flipped signal
    console.print("[bold]Signal direction analysis:[/]")
    original_hit = df["bet_won"].mean()
    flipped_hit = 1 - original_hit  # if we bet the opposite, we win when bet_won is False
    n_bull = (df["primary_signal"] > 0).sum()
    n_bear = (df["primary_signal"] < 0).sum()

    sigtab = Table()
    sigtab.add_column("variant")
    sigtab.add_column("hit rate")
    sigtab.add_column("n")
    sigtab.add_column("vs 50/50 (bps)")
    sigtab.add_row("original (mean reversion)", f"{original_hit:.3f}",
                   f"{len(df):,}", f"{(original_hit-0.5)*10000:+.0f}")
    sigtab.add_row("FLIPPED (momentum interp)", f"{flipped_hit:.3f}",
                   f"{len(df):,}", f"{(flipped_hit-0.5)*10000:+.0f}")
    console.print(sigtab)
    console.print()

    # 3. Edge-over-market analysis
    console.print("[bold]Edge over Kalshi implied probability:[/]")
    # For each row, compute "market thinks YES wins with prob market_implied_p".
    # Our flipped (momentum) signal predicts YES wins when primary is NEGATIVE (bear -> flip -> YES).
    # Equivalent: our momentum prediction "P(YES) = 1 if primary < 0, else 0"
    # That's a hard 0/1 prediction. The actual model would output a probability.
    # For now: empirically, what's P(YES|primary<0) and P(YES|primary>0)?

    p_yes_given_bull = df.loc[df["primary_signal"] > 0, "yes_won"].mean()
    p_yes_given_bear = df.loc[df["primary_signal"] < 0, "yes_won"].mean()
    avg_market_p_bull = df.loc[df["primary_signal"] > 0, "market_implied_p"].mean()
    avg_market_p_bear = df.loc[df["primary_signal"] < 0, "market_implied_p"].mean()

    edge = Table()
    edge.add_column("setup")
    edge.add_column("our P(YES win)")
    edge.add_column("avg market P(YES)")
    edge.add_column("edge (pp)")
    edge.add_column("n")
    edge.add_row(
        "bull-shaped (z<0, primary=+1)",
        f"{p_yes_given_bull:.3f}",
        f"{avg_market_p_bull:.3f}",
        f"{(p_yes_given_bull - avg_market_p_bull)*100:+.1f}",
        f"{n_bull:,}",
    )
    edge.add_row(
        "bear-shaped (z>0, primary=-1)",
        f"{p_yes_given_bear:.3f}",
        f"{avg_market_p_bear:.3f}",
        f"{(p_yes_given_bear - avg_market_p_bear)*100:+.1f}",
        f"{n_bear:,}",
    )
    console.print(edge)

    # 4. Bet-by-bet expected value with momentum strategy
    console.print("\n[bold]Expected value of MOMENTUM (flipped) strategy after fees:[/]")
    # When we see a bear-shaped signal (z>0, original primary=-1):
    #   momentum interpretation: bet YES (price will keep going up)
    #   pay yes_ask_close cents to enter
    #   win 100 cents if YES wins, else lose entry cost
    #   Kalshi taker fee ~ 3 cents at 50c price
    fee_estimate = 3
    bear_rows = df[df["primary_signal"] < 0].copy()
    # Momentum bets YES on bear-shaped signals
    bear_rows["entry_cost"] = bear_rows["yes_ask_close"]
    bear_rows["payout"] = bear_rows["yes_won"].astype(int) * 100
    bear_rows["net_pnl"] = bear_rows["payout"] - bear_rows["entry_cost"] - fee_estimate
    bear_valid = bear_rows.dropna(subset=["entry_cost"])

    bull_rows = df[df["primary_signal"] > 0].copy()
    # Momentum bets NO on bull-shaped signals (NO entry cost = 100 - yes_bid_close)
    bull_rows["entry_cost"] = 100 - bull_rows["yes_bid_close"]
    bull_rows["payout"] = (1 - bull_rows["yes_won"].astype(int)) * 100
    bull_rows["net_pnl"] = bull_rows["payout"] - bull_rows["entry_cost"] - fee_estimate
    bull_valid = bull_rows.dropna(subset=["entry_cost"])

    pnl_tab = Table()
    pnl_tab.add_column("strategy leg")
    pnl_tab.add_column("n valid")
    pnl_tab.add_column("avg entry (c)")
    pnl_tab.add_column("hit rate")
    pnl_tab.add_column("avg net PnL (c)")
    pnl_tab.add_column("total PnL (c)")
    pnl_tab.add_row(
        "bear-shaped -> bet YES (momentum)",
        f"{len(bear_valid):,}",
        f"{bear_valid['entry_cost'].mean():.1f}",
        f"{(bear_valid['payout'] > 0).mean():.3f}",
        f"{bear_valid['net_pnl'].mean():+.2f}",
        f"{bear_valid['net_pnl'].sum():+,.0f}",
    )
    pnl_tab.add_row(
        "bull-shaped -> bet NO (momentum)",
        f"{len(bull_valid):,}",
        f"{bull_valid['entry_cost'].mean():.1f}",
        f"{(bull_valid['payout'] > 0).mean():.3f}",
        f"{bull_valid['net_pnl'].mean():+.2f}",
        f"{bull_valid['net_pnl'].sum():+,.0f}",
    )
    combined_pnl = pd.concat([bear_valid["net_pnl"], bull_valid["net_pnl"]])
    pnl_tab.add_row(
        "combined",
        f"{len(combined_pnl):,}",
        "-",
        f"{((bear_valid['payout']>0).sum() + (bull_valid['payout']>0).sum())/(len(bear_valid)+len(bull_valid)):.3f}",
        f"{combined_pnl.mean():+.2f}",
        f"{combined_pnl.sum():+,.0f}",
    )
    console.print(pnl_tab)

    console.print(
        f"\n[dim]If 'combined avg net PnL' is meaningfully positive (>+1c/trade) "
        f"the momentum-flipped strategy might be a real edge. If it's near zero "
        f"or negative, fees + spread eat the directional advantage.[/]"
    )


if __name__ == "__main__":
    main()
