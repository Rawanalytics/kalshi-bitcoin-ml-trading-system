"""Null-hypothesis test: what's the edge of blanket NO bets across ALL Kalshi markets?

If betting NO on every market in our window yields ~0pp edge over Kalshi's
quote, then any signal-specific edge we find is genuine. If blanket NO yields
+5-8pp edge (matching our bear-flow finding), then our measurement has a bias
or the period is anomalous, and the bear-flow result is suspect.

For each market: pick a reference quote (mid candle, e.g., 7 min into the
market's life), and check if NO won at settlement. Compute per-trade EV.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

console = Console()


def load_kalshi_candles(base: Path) -> pd.DataFrame:
    files = sorted(base.glob("*/*.parquet"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["end_period_ts"] = pd.to_datetime(df["end_period_ts"], utc=True)
    return df.sort_values(["market_ticker", "end_period_ts"]).reset_index(drop=True)


def implied_prob(c: pd.Series) -> float | None:
    bid = c.get("yes_bid_close")
    ask = c.get("yes_ask_close")
    if pd.notna(bid) and pd.notna(ask) and ask > bid > 0:
        return (bid + ask) / 200.0
    cl = c.get("yes_close")
    if pd.notna(cl) and cl > 0:
        return cl / 100.0
    return None


def main(start: str, end: str, ref_minute: int) -> None:
    """For each KXBTC15M market that closed in [start, end], pick the candle
    closest to (close_time - ref_minute_offset_from_close), get its mid-quote
    as the entry probability, and compute realized PnL of betting NO."""
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")

    console.print(f"[bold]Loading all Kalshi candles...[/]")
    candles = load_kalshi_candles(Path("data/kalshi/candles"))
    console.print(f"  {len(candles):,} candle rows across {candles['market_ticker'].nunique()} markets")

    rows = []
    for ticker, mc in candles.groupby("market_ticker"):
        mc = mc.sort_values("end_period_ts").reset_index(drop=True)
        if mc.empty:
            continue
        # Last candle's end_period_ts as proxy for market close time
        market_close = mc["end_period_ts"].max()
        if market_close < start_ts or market_close > end_ts:
            continue

        # Reference time: ref_minute candles in (mid-life of the market, where ref_minute=7 means
        # 7 minutes into the market's 15-minute life)
        market_open_approx = market_close - pd.Timedelta(minutes=15)
        ref_ts = market_open_approx + pd.Timedelta(minutes=ref_minute)
        # Pick the candle whose end_period_ts is the smallest >= ref_ts
        future = mc[mc["end_period_ts"] >= ref_ts]
        if future.empty:
            continue
        ref_candle = future.iloc[0]

        market_p = implied_prob(ref_candle)
        if market_p is None:
            continue

        # Realized outcome from last candle
        last = mc.iloc[-1]
        last_yes_close = last.get("yes_close")
        if pd.isna(last_yes_close):
            last_yes_close = last.get("yes_bid_close") or last.get("yes_ask_close")
        if pd.isna(last_yes_close):
            continue
        yes_won = bool(last_yes_close >= 50)

        rows.append({
            "market_ticker": ticker,
            "market_close": market_close,
            "market_implied_p": market_p,
            "yes_won": yes_won,
            "yes_ask_close": ref_candle.get("yes_ask_close"),
            "yes_bid_close": ref_candle.get("yes_bid_close"),
        })

    df = pd.DataFrame(rows)
    console.print(f"\n[bold]Markets in window [{start} -> {end}], with usable mid-life quote:[/]")
    console.print(f"  n = {len(df):,}")

    if df.empty:
        console.print("[red]No markets in window. Adjust start/end or check candle backfill.[/]")
        return

    # Stats
    yes_won_rate = df["yes_won"].mean()
    avg_market_p = df["market_implied_p"].mean()
    console.print(f"  YES win rate (realized): {yes_won_rate:.3f}")
    console.print(f"  Mean implied YES prob:   {avg_market_p:.3f}")

    # Blanket NO bet: pay (1 - yes_ask_close) per contract, win 100 if YES doesn't win
    # Use yes_ask_close as conservative entry for NO (you'd actually pay 100 - yes_bid)
    # Actually for NO, entry cost = 100 - yes_bid (selling YES at bid = buying NO at ask)
    # But to be conservative, let's use the midpoint as entry (favorable to us, but consistent
    # with how we measured signal edge)
    df = df.dropna(subset=["yes_ask_close", "yes_bid_close"])
    df["no_entry_mid"] = 100 - (df["yes_ask_close"] + df["yes_bid_close"]) / 2  # NO entry at YES mid
    df["no_payoff"] = (~df["yes_won"]).astype(int) * 100
    df["no_pnl_gross"] = df["no_payoff"] - df["no_entry_mid"]
    df["no_pnl_net"] = df["no_pnl_gross"] - 3  # ~3c taker fee

    # Compare to NO at proper bid (less favorable, what we'd actually pay):
    df["no_entry_real"] = 100 - df["yes_bid_close"]
    df["no_pnl_real_gross"] = df["no_payoff"] - df["no_entry_real"]
    df["no_pnl_real_net"] = df["no_pnl_real_gross"] - 3

    console.print(f"\n[bold]Blanket NO at MIDPOINT entry:[/]")
    t = Table()
    t.add_column("metric")
    t.add_column("value")
    t.add_row("hit rate (NO wins)", f"{(~df['yes_won']).mean():.3f}")
    t.add_row("avg NO entry cost (c)", f"{df['no_entry_mid'].mean():.1f}")
    t.add_row("Kalshi-implied P(NO)", f"{1 - avg_market_p:.3f}")
    t.add_row("avg PnL gross (c/trade)", f"{df['no_pnl_gross'].mean():+.2f}")
    t.add_row("avg PnL net (c/trade)", f"{df['no_pnl_net'].mean():+.2f}")
    t.add_row("total PnL net (c)", f"{df['no_pnl_net'].sum():+,.0f}")
    t.add_row("NO-side edge (pp)", f"{((~df['yes_won']).mean() - (1 - avg_market_p)) * 100:+.1f}")
    console.print(t)

    console.print(f"\n[bold]Blanket NO at REALISTIC entry (paying 100 - yes_bid):[/]")
    t2 = Table()
    t2.add_column("metric")
    t2.add_column("value")
    t2.add_row("avg NO entry cost (c)", f"{df['no_entry_real'].mean():.1f}")
    t2.add_row("avg PnL gross (c/trade)", f"{df['no_pnl_real_gross'].mean():+.2f}")
    t2.add_row("avg PnL net (c/trade)", f"{df['no_pnl_real_net'].mean():+.2f}")
    t2.add_row("total PnL net (c)", f"{df['no_pnl_real_net'].sum():+,.0f}")
    console.print(t2)

    console.print(
        f"\n[dim]If blanket NO shows ~0c per trade after fees, our bear-flow result is likely "
        f"genuine signal. If blanket NO shows similar magnitude to bear-flow (+5c+), our "
        f"measurement is biased and the apparent signal-specific edge is suspect.[/]"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-04-25T00:00:00",
                    help="window start (UTC ISO)")
    ap.add_argument("--end", default="2026-04-29T00:00:00",
                    help="window end (UTC ISO)")
    ap.add_argument("--ref-minute", type=int, default=7,
                    help="reference quote at N minutes into market's life (default 7)")
    args = ap.parse_args()
    main(start=args.start, end=args.end, ref_minute=args.ref_minute)
