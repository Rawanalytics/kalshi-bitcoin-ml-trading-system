"""Bull-side mirror of test_tail_thresholds.py - null check on YES-side.

A friend's working model trades both yes and no. The bear-flow null result
(flow_z < -threshold -> bet NO -> HTS shows zero gross edge) only covers half
the strategy space. The bull side had not been tested at all.

If bull-flow shows DIFFERENT behavior from bear-flow:
    - asymmetry is itself information (different participant mix on yes vs no)
    - the mispricing-framework pivot needs to handle each side separately
If bull-flow shows IDENTICAL null behavior:
    - the directional-flow signal class IS dead under HTS execution regardless of side
    - confirms that my friend's edge must come from the mispricing framework / TB
      execution, not just from "trading both sides"

For each threshold in [3.0, 3.5, 4.0, 5.0, 6.0, 7.0] (positive z, bet YES):
    n signals, hit rate (YES wins), avg PnL, total PnL, % positive days, daily std.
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
from src.features.order_flow import flow_zscore_at_bars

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


def load_kalshi_candles(base: Path) -> dict:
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


def get_entry_yes(trades_base: Path, ticker: str, signal_ts: pd.Timestamp) -> int | None:
    files = list(trades_base.glob(f"*/{ticker}.parquet"))
    if not files:
        return None
    try:
        df = pd.read_parquet(files[0])
    except (OSError, Exception):
        return None
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    after = df[df["ts"] >= signal_ts]
    if after.empty:
        return None
    return int(after.iloc[0]["yes_price"])


def collect_bull_signal_outcomes(
    bars_sorted: pd.DataFrame,
    flow_z: pd.Series,
    candles_by_market: dict,
    trades_base: Path,
) -> pd.DataFrame:
    """Build outcome table for every bar with positive z (bull-side candidates).

    For YES bets:
        entry cost = entry_yes (cents)
        payoff = 100c if yes_won else 0c
        pnl = payoff - entry_yes - 3c fees
    """
    rows = []
    z_arr = flow_z.to_numpy()
    n = len(bars_sorted)
    for i in range(n):
        if i < 60:
            continue
        z = z_arr[i]
        if not np.isfinite(z):
            continue
        # Only positive z = bull-side candidates
        if z <= 0.0:
            continue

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
        entry_yes = get_entry_yes(trades_base, ticker, signal_ts)
        if entry_yes is None:
            continue

        # YES-side PnL math
        yes_payoff = 100.0 if yes_won else 0.0
        pnl_net = yes_payoff - entry_yes - 3.0

        rows.append({
            "signal_ts": signal_ts,
            "z": float(z),
            "yes_won": yes_won,
            "label": int(yes_won),  # YES side: label=1 means our bet won
            "pnl_net": pnl_net,
            "entry_yes": entry_yes,
        })
    return pd.DataFrame(rows)


def per_day_stats(df: pd.DataFrame) -> tuple[float, float, int, int]:
    if df.empty:
        return 0.0, 0.0, 0, 0
    daily = df.groupby(df["signal_ts"].dt.date)["pnl_net"].agg(["sum", "count"])
    n_days = len(daily)
    if n_days == 0:
        return 0.0, 0.0, 0, 0
    pct_pos = float((daily["sum"] > 0).mean())
    std_daily = float(daily["sum"].std()) if n_days > 1 else 0.0
    avg_signals = float(daily["count"].mean())
    return pct_pos, std_daily, n_days, int(avg_signals)


def main(hours: int) -> None:
    console.print(f"[bold]Loading data + computing bull-flow z-scores over {hours}h...[/]")
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=hours)
    store = TickStore(Path("data"), exchange="coinbase", product="BTC-USD")
    ticks = store.read_range(start, end).sort_values("ts").reset_index(drop=True)
    console.print(f"  {len(ticks):,} ticks loaded")

    bars = dollar_bars(ticks, 50_000)
    bars_sorted = bars.sort_values("close_ts").reset_index(drop=True)
    console.print(f"  {len(bars_sorted):,} dollar bars built")

    flow_z = flow_zscore_at_bars(ticks, bars_sorted, window_s=60, rolling_bars=200)

    candles_by_market = load_kalshi_candles(Path("data/kalshi/candles"))
    trades_base = Path("data/kalshi/trades")

    console.print(f"  collecting outcomes for all bull-z bars...")
    df = collect_bull_signal_outcomes(bars_sorted, flow_z, candles_by_market, trades_base)
    console.print(f"  {len(df)} bull-side bars with full outcome data\n")

    if df.empty:
        console.print("[red]No bull-side bars with outcomes. Bailing.[/]")
        return

    console.print(f"[bold]Bull-flow tail-threshold sweep (bet YES, hold to settlement):[/]")
    t = Table()
    t.add_column("z >")
    t.add_column("n signals")
    t.add_column("signals/day")
    t.add_column("YES win rate")
    t.add_column("avg PnL (c)")
    t.add_column("total PnL (c)")
    t.add_column("% pos days")
    t.add_column("daily PnL std")
    t.add_column("n days")

    for thresh in [3.0, 3.5, 4.0, 5.0, 6.0, 7.0]:
        sub = df[df["z"] > thresh].copy()
        n_keep = len(sub)
        if n_keep == 0:
            t.add_row(f"{thresh:.1f}", "0", "-", "-", "-", "-", "-", "-", "-")
            continue
        hr = sub["label"].mean()
        avg_pnl = sub["pnl_net"].mean()
        total_pnl = sub["pnl_net"].sum()
        pct_pos, std_daily, n_days, avg_per_day = per_day_stats(sub)
        t.add_row(
            f"{thresh:.1f}",
            f"{n_keep}",
            f"{avg_per_day}",
            f"{hr:.3f}",
            f"{avg_pnl:+.2f}",
            f"{total_pnl:+,.0f}",
            f"{100*pct_pos:.0f}%",
            f"{std_daily:+,.0f}",
            f"{n_days}",
        )
    console.print(t)

    console.print(
        f"\n[dim]Compare to the bear-flow result (test_tail_thresholds.py). If bull-side shows similar -3c "
        f"flat behavior, signal class is symmetrically dead under HTS. If bull shows "
        f"different behavior (positive edge OR steeper degradation), there's asymmetry "
        f"information worth investigating.[/]"
    )

    console.print(f"\n[bold]Z-score distribution (bull-side, positive z):[/]")
    pos_z = df["z"].to_numpy()
    qs = np.percentile(pos_z, [50, 75, 90, 95, 99, 99.5, 99.9])
    qt = Table()
    qt.add_column("percentile")
    qt.add_column("z")
    for p, q in zip([50, 75, 90, 95, 99, 99.5, 99.9], qs):
        qt.add_row(f"P{p}", f"{q:.2f}")
    console.print(qt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=720)
    args = ap.parse_args()
    main(hours=args.hours)
