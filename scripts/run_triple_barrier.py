"""Run triple-barrier simulation on all historical bear-flow signal events.

Compares hold-to-settlement (current v0.5 baseline) vs triple-barrier execution
across various TP/SL parameter combinations. Reports per-day and aggregate
PnL improvement.

Output: data/tb_results.parquet with one row per (signal, config) - for
downstream meta-classifier training.

Usage:
    python -m scripts.run_triple_barrier --hours 168 --window-s 60 --threshold 3.0
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from src.data.tick_store import TickStore
from src.data.bars import dollar_bars
from src.features.order_flow import flow_zscore_at_bars, compute_flow_signals
from src.labels.triple_barrier_sim import (
    TripleBarrierConfig,
    load_market_trades,
    simulate_one_entry,
)

logging.basicConfig(level=logging.WARNING)
console = Console()

ET = ZoneInfo("America/New_York")


def market_close_for_signal(signal_ts: pd.Timestamp) -> pd.Timestamp:
    minute = signal_ts.minute
    next_offset = 15 - (minute % 15)
    target = (signal_ts + pd.Timedelta(minutes=next_offset)).replace(second=0, microsecond=0)
    return target.replace(minute=(target.minute // 15) * 15)


def construct_ticker(close_ts_utc: pd.Timestamp) -> str:
    et = close_ts_utc.to_pydatetime().astimezone(ET)
    return (f"KXBTC15M-{et.strftime('%y')}{et.strftime('%b').upper()}"
            f"{et.strftime('%d')}{et.strftime('%H%M')}-{et.strftime('%M')}")


def load_kalshi_candles(base: Path) -> dict[str, pd.DataFrame]:
    files = sorted(base.glob("*/*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["end_period_ts"] = pd.to_datetime(df["end_period_ts"], utc=True)
    return {t: g.sort_values("end_period_ts").reset_index(drop=True)
            for t, g in df.groupby("market_ticker")}


def get_yes_won(market_candles: pd.DataFrame) -> bool | None:
    """From last candle of a market, determine if YES won."""
    if market_candles.empty:
        return None
    last = market_candles.iloc[-1]
    last_yes = last.get("yes_close")
    if pd.isna(last_yes):
        last_yes = last.get("yes_bid_close") or last.get("yes_ask_close")
    if pd.isna(last_yes):
        return None
    return bool(last_yes >= 50)


def main(hours: int, window_s: int, threshold: float, tp_cents: float,
         sl_cents: float) -> None:
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=hours)

    console.print(f"[bold]Loading BTC ticks for last {hours}h...[/]")
    store = TickStore(Path("data"), exchange="coinbase", product="BTC-USD")
    ticks = store.read_range(start, end).sort_values("ts").reset_index(drop=True)
    console.print(f"  {len(ticks):,} ticks  ({ticks['ts'].min()} -> {ticks['ts'].max()})")

    bars = dollar_bars(ticks, 50_000)
    flow_z = flow_zscore_at_bars(ticks, bars, window_s=window_s, rolling_bars=200)
    sigs = compute_flow_signals(flow_z, threshold=threshold)
    bars_sorted = bars.sort_values("close_ts").reset_index(drop=True)
    sigs_aligned = sigs.reindex(bars_sorted.index).fillna(0).astype(int)

    bear_idx = np.where(sigs_aligned.to_numpy() == -1)[0]
    console.print(f"[bold]Found {len(bear_idx)} bear-flow signals[/]")

    candles_by_market = load_kalshi_candles(Path("data/kalshi/candles"))
    trades_base = Path("data/kalshi/trades")
    config = TripleBarrierConfig(tp_cents=tp_cents, sl_cents=sl_cents,
                                 fee_cents=3.0, use_midpoint_entry=True)

    results = []
    n_no_market = 0
    n_no_trades = 0
    n_no_yes_won = 0

    for i in bear_idx:
        signal_ts = pd.Timestamp(bars_sorted["close_ts"].iloc[i])
        if signal_ts.tzinfo is None:
            signal_ts = signal_ts.tz_localize("UTC")
        market_close = market_close_for_signal(signal_ts)
        ticker = construct_ticker(market_close)

        mc = candles_by_market.get(ticker)
        if mc is None or mc.empty:
            n_no_market += 1
            continue
        yes_won = get_yes_won(mc)
        if yes_won is None:
            n_no_yes_won += 1
            continue

        market_trades = load_market_trades(trades_base, ticker)
        if market_trades is None or market_trades.empty:
            n_no_trades += 1
            continue

        result = simulate_one_entry(
            market_trades=market_trades,
            entry_ts=signal_ts,
            market_close_ts=market_close,
            yes_won_at_settlement=yes_won,
            config=config,
        )
        if result is None:
            continue

        results.append({
            "signal_ts": signal_ts,
            "market_ticker": ticker,
            "outcome": result.outcome,
            "entry_yes_price": result.entry_price,
            "exit_yes_price": result.exit_price,
            "pnl_gross": result.pnl_gross,
            "pnl_net": result.pnl_net,
            "holding_minutes": result.holding_minutes,
            "yes_won": yes_won,
        })

    df = pd.DataFrame(results)
    console.print(f"\n[bold]Triple-barrier simulation complete:[/]")
    console.print(f"  signals processed:        {len(df)}")
    console.print(f"  signals with no market:   {n_no_market}")
    console.print(f"  signals with no trades:   {n_no_trades}  <- if high, trades backfill insufficient")
    console.print(f"  signals with no settle:   {n_no_yes_won}")

    if df.empty:
        console.print("[red]No simulations completed. Check trades data on disk.[/]")
        return

    # Outcome breakdown
    console.print(f"\n[bold]Outcome breakdown:[/]")
    outcome_t = Table()
    outcome_t.add_column("outcome")
    outcome_t.add_column("count")
    outcome_t.add_column("%")
    outcome_t.add_column("avg gross PnL (c)")
    outcome_t.add_column("avg net PnL (c)")
    for outcome in ["tp", "sl", "settle_win", "settle_loss"]:
        sub = df[df["outcome"] == outcome]
        if not sub.empty:
            outcome_t.add_row(
                outcome,
                f"{len(sub)}",
                f"{100*len(sub)/len(df):.1f}%",
                f"{sub['pnl_gross'].mean():+.2f}",
                f"{sub['pnl_net'].mean():+.2f}",
            )
    console.print(outcome_t)

    # Aggregate comparison: TB vs hold-to-settlement
    console.print(f"\n[bold]Aggregate per-signal PnL (c/contract):[/]")
    # Hold-to-settlement PnL: if yes_won = False (NO won), entry cost = 100-entry_yes,
    # payout 100, gross = 100 - (100-entry_yes) = entry_yes. If yes_won, payout 0,
    # loss = (100 - entry_yes). Use entry_yes_price as the entry assumption.
    df["hts_gross"] = np.where(
        ~df["yes_won"], df["entry_yes_price"], df["entry_yes_price"] - 100.0
    )
    df["hts_net"] = df["hts_gross"] - 3.0  # entry fee only

    agg_t = Table()
    agg_t.add_column("execution")
    agg_t.add_column("avg gross")
    agg_t.add_column("avg net")
    agg_t.add_column("total net")
    agg_t.add_column("hit rate")
    agg_t.add_column("avg holding (min)")
    agg_t.add_row(
        "Triple-barrier",
        f"{df['pnl_gross'].mean():+.2f}",
        f"{df['pnl_net'].mean():+.2f}",
        f"{df['pnl_net'].sum():+,.0f}",
        f"{(df['pnl_net'] > 0).mean():.3f}",
        f"{df['holding_minutes'].mean():.1f}",
    )
    agg_t.add_row(
        "Hold to settlement",
        f"{df['hts_gross'].mean():+.2f}",
        f"{df['hts_net'].mean():+.2f}",
        f"{df['hts_net'].sum():+,.0f}",
        f"{(df['hts_net'] > 0).mean():.3f}",
        "15.0",
    )
    console.print(agg_t)

    # Per-day breakdown
    df["day"] = df["signal_ts"].dt.date.astype(str)
    console.print(f"\n[bold]Per-day TB net PnL (c/contract):[/]")
    day_t = Table()
    day_t.add_column("day")
    day_t.add_column("n")
    day_t.add_column("TB avg net")
    day_t.add_column("HTS avg net")
    day_t.add_column("delta")
    for day, sub in df.groupby("day"):
        tb_pnl = sub["pnl_net"].mean()
        hts_pnl = sub["hts_net"].mean()
        day_t.add_row(
            day, f"{len(sub)}",
            f"{tb_pnl:+.2f}", f"{hts_pnl:+.2f}",
            f"{tb_pnl - hts_pnl:+.2f}",
        )
    console.print(day_t)

    # Save for downstream
    out = Path("data/tb_results.parquet")
    df.to_parquet(out, index=False)
    console.print(f"\n[dim]Wrote {out}[/]")
    console.print(
        f"\n[dim]Robust signal: TB beats HTS by 2+c per trade AND TB stable across days "
        f"(positive in 5+/7 days). Otherwise we pivot.[/]"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=168)
    ap.add_argument("--window-s", type=int, default=60)
    ap.add_argument("--threshold", type=float, default=3.0)
    ap.add_argument("--tp-cents", type=float, default=25.0,
                    help="take-profit barrier in cents (e.g., 25 = exit when up 25c)")
    ap.add_argument("--sl-cents", type=float, default=20.0,
                    help="stop-loss barrier in cents")
    args = ap.parse_args()
    main(hours=args.hours, window_s=args.window_s, threshold=args.threshold,
         tp_cents=args.tp_cents, sl_cents=args.sl_cents)
