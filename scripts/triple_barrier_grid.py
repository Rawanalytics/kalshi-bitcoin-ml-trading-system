"""Triple-barrier parameter grid: load BTC data + signals once, then simulate
multiple TP/SL combinations and report comparison.

Reasoning for grid choice:
  - Kalshi trades in 1-cent ticks with ~5-10c spreads. TPs below 10c are noise.
  - Maximum NO gain from 50c entry is ~50c. Maximum loss similarly.
  - We test 6 combinations spanning the realistic space:
      (15, 15) symmetric tight    (25, 25) symmetric medium   (35, 35) symmetric wide
      (15, 30) wide SL            (30, 15) wide TP            (50, 50) ~= hold-to-settle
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

# 6 TP/SL combinations
GRID = [
    (15, 15), (25, 25), (35, 35),
    (15, 30), (30, 15), (50, 50),
]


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
    if market_candles.empty:
        return None
    last = market_candles.iloc[-1]
    last_yes = last.get("yes_close")
    if pd.isna(last_yes):
        last_yes = last.get("yes_bid_close") or last.get("yes_ask_close")
    if pd.isna(last_yes):
        return None
    return bool(last_yes >= 50)


def main(hours: int, window_s: int, threshold: float) -> None:
    console.print(f"[bold]Loading {hours}h of BTC ticks + signals (one-time setup)...[/]")
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=hours)

    store = TickStore(Path("data"), exchange="coinbase", product="BTC-USD")
    ticks = store.read_range(start, end).sort_values("ts").reset_index(drop=True)
    bars = dollar_bars(ticks, 50_000)
    flow_z = flow_zscore_at_bars(ticks, bars, window_s=window_s, rolling_bars=200)
    sigs = compute_flow_signals(flow_z, threshold=threshold)
    bars_sorted = bars.sort_values("close_ts").reset_index(drop=True)
    sigs_aligned = sigs.reindex(bars_sorted.index).fillna(0).astype(int)
    bear_idx = np.where(sigs_aligned.to_numpy() == -1)[0]
    console.print(f"  {len(ticks):,} ticks -> {len(bars):,} bars -> {len(bear_idx)} bear-flow signals\n")

    candles_by_market = load_kalshi_candles(Path("data/kalshi/candles"))
    trades_base = Path("data/kalshi/trades")

    # Pre-resolve each signal's metadata (market, yes_won) once
    signal_setups = []
    for i in bear_idx:
        signal_ts = pd.Timestamp(bars_sorted["close_ts"].iloc[i])
        if signal_ts.tzinfo is None:
            signal_ts = signal_ts.tz_localize("UTC")
        market_close = market_close_for_signal(signal_ts)
        ticker = construct_ticker(market_close)
        mc = candles_by_market.get(ticker)
        if mc is None or mc.empty:
            continue
        yes_won = get_yes_won(mc)
        if yes_won is None:
            continue
        market_trades = load_market_trades(trades_base, ticker)
        if market_trades is None or market_trades.empty:
            continue
        signal_setups.append({
            "signal_ts": signal_ts,
            "market_close": market_close,
            "ticker": ticker,
            "yes_won": yes_won,
            "trades": market_trades,
        })
    console.print(f"  {len(signal_setups)} signals with full data -> simulating each on grid\n")

    # Run grid
    grid_results = {}
    for tp, sl in GRID:
        cfg = TripleBarrierConfig(tp_cents=tp, sl_cents=sl, fee_cents=3.0,
                                  use_midpoint_entry=True)
        outcomes = []
        for s in signal_setups:
            r = simulate_one_entry(
                market_trades=s["trades"],
                entry_ts=s["signal_ts"],
                market_close_ts=s["market_close"],
                yes_won_at_settlement=s["yes_won"],
                config=cfg,
            )
            if r is None:
                continue
            outcomes.append({
                "outcome": r.outcome,
                "entry_yes": r.entry_price,
                "pnl_net": r.pnl_net,
                "pnl_gross": r.pnl_gross,
                "holding_min": r.holding_minutes,
                "yes_won": s["yes_won"],
                "day": s["signal_ts"].strftime("%Y-%m-%d"),
            })
        df = pd.DataFrame(outcomes)
        # Hold-to-settlement comparison
        df["hts_gross"] = np.where(~df["yes_won"], df["entry_yes"], df["entry_yes"] - 100.0)
        df["hts_net"] = df["hts_gross"] - 3.0
        grid_results[(tp, sl)] = df

    # Summary table
    console.print(f"[bold]Triple-barrier grid (TP_cents, SL_cents):[/]")
    summary = Table()
    summary.add_column("TP/SL")
    summary.add_column("avg net (c)")
    summary.add_column("hit rate")
    summary.add_column("% TP")
    summary.add_column("% SL")
    summary.add_column("% settle")
    summary.add_column("avg hold (min)")
    for (tp, sl), df in grid_results.items():
        n = len(df)
        if n == 0:
            continue
        tp_pct = (df["outcome"] == "tp").mean() * 100
        sl_pct = (df["outcome"] == "sl").mean() * 100
        settle_pct = df["outcome"].str.startswith("settle").mean() * 100
        summary.add_row(
            f"{tp}/{sl}",
            f"{df['pnl_net'].mean():+.2f}",
            f"{(df['pnl_net'] > 0).mean():.3f}",
            f"{tp_pct:.0f}%",
            f"{sl_pct:.0f}%",
            f"{settle_pct:.0f}%",
            f"{df['holding_min'].mean():.1f}",
        )
    console.print(summary)

    # Hold-to-settlement baseline (from any grid entry - same baseline)
    any_df = next(iter(grid_results.values()))
    console.print(f"\n[bold]Baseline (hold to settlement, no TB):[/]")
    baseline = Table()
    baseline.add_column("avg net (c)")
    baseline.add_column("hit rate")
    baseline.add_row(
        f"{any_df['hts_net'].mean():+.2f}",
        f"{(any_df['hts_net'] > 0).mean():.3f}",
    )
    console.print(baseline)

    # Per-day for the best config
    best_cfg = max(grid_results.items(), key=lambda kv: kv[1]["pnl_net"].mean())
    (best_tp, best_sl), best_df = best_cfg
    console.print(f"\n[bold]Per-day breakdown for best config TP={best_tp}/SL={best_sl}:[/]")
    day_t = Table()
    day_t.add_column("day")
    day_t.add_column("n")
    day_t.add_column("TB avg net")
    day_t.add_column("HTS avg net")
    day_t.add_column("delta")
    for day, sub in best_df.groupby("day"):
        tb_pnl = sub["pnl_net"].mean()
        hts_pnl = sub["hts_net"].mean()
        day_t.add_row(
            day, f"{len(sub)}",
            f"{tb_pnl:+.2f}", f"{hts_pnl:+.2f}",
            f"{tb_pnl - hts_pnl:+.2f}",
        )
    console.print(day_t)

    # Save the best-config results for downstream meta-classifier training
    out = Path("data/tb_results.parquet")
    best_df.to_parquet(out, index=False)
    console.print(f"\n[dim]Saved best-config results to {out} for meta-classifier training[/]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=168)
    ap.add_argument("--window-s", type=int, default=60)
    ap.add_argument("--threshold", type=float, default=3.0)
    args = ap.parse_args()
    main(hours=args.hours, window_s=args.window_s, threshold=args.threshold)
