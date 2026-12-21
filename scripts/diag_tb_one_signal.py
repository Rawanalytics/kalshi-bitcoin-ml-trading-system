"""Diagnostic: trace a single bear-flow signal through the TB simulator step-by-step."""

from __future__ import annotations

from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from rich.console import Console

from src.data.tick_store import TickStore
from src.data.bars import dollar_bars
from src.features.order_flow import flow_zscore_at_bars, compute_flow_signals
from src.labels.triple_barrier_sim import load_market_trades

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


def main() -> None:
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=72)
    console.print("[bold]Loading recent BTC ticks...[/]")
    store = TickStore(Path("data"), exchange="coinbase", product="BTC-USD")
    ticks = store.read_range(start, end).sort_values("ts").reset_index(drop=True)
    bars = dollar_bars(ticks, 50_000)
    flow_z = flow_zscore_at_bars(ticks, bars, window_s=60, rolling_bars=200)
    sigs = compute_flow_signals(flow_z, threshold=3.0)
    bars_sorted = bars.sort_values("close_ts").reset_index(drop=True)
    sigs_aligned = sigs.reindex(bars_sorted.index).fillna(0).astype(int)
    bear_idx = np.where(sigs_aligned.to_numpy() == -1)[0]
    console.print(f"  found {len(bear_idx)} bear-flow signals")

    if len(bear_idx) == 0:
        return

    # Pick the middle one (avoid edge-of-data issues)
    pick_i = bear_idx[len(bear_idx) // 2]
    signal_ts = pd.Timestamp(bars_sorted["close_ts"].iloc[pick_i])
    if signal_ts.tzinfo is None:
        signal_ts = signal_ts.tz_localize("UTC")
    market_close = market_close_for_signal(signal_ts)
    ticker = construct_ticker(market_close)

    console.print(f"\n[bold]Signal:[/]")
    console.print(f"  signal_ts:     {signal_ts}")
    console.print(f"  market_close:  {market_close}")
    console.print(f"  ticker:        {ticker}")

    market_trades = load_market_trades(Path("data/kalshi/trades"), ticker)
    if market_trades is None or market_trades.empty:
        console.print(f"[red]  No trades found for ticker![/]")
        return

    console.print(f"\n[bold]Trade data for {ticker}:[/]")
    console.print(f"  total trades: {len(market_trades)}")
    console.print(f"  ts dtype:     {market_trades['ts'].dtype}")
    console.print(f"  ts min:       {market_trades['ts'].min()}")
    console.print(f"  ts max:       {market_trades['ts'].max()}")
    console.print(f"  yes_price min/max: {market_trades['yes_price'].min()} / {market_trades['yes_price'].max()}")

    console.print(f"\n[bold]First 5 trades:[/]")
    print(market_trades.head().to_string())

    console.print(f"\n[bold]Trades >= signal_ts:[/]")
    after = market_trades[market_trades["ts"] >= signal_ts]
    console.print(f"  count: {len(after)}")
    if len(after) > 0:
        console.print(f"  first trade ts: {after.iloc[0]['ts']}")
        console.print(f"  first trade yes_price: {after.iloc[0]['yes_price']}")

    console.print(f"\n[bold]Trades > signal_ts (excludes entry, used for barrier walking):[/]")
    after_strict = market_trades[market_trades["ts"] > signal_ts]
    console.print(f"  count: {len(after_strict)}")

    console.print(f"\n[bold]Trades in (signal_ts, market_close]:[/]")
    in_window = market_trades[(market_trades["ts"] > signal_ts)
                              & (market_trades["ts"] <= market_close)]
    console.print(f"  count: {len(in_window)}")
    if len(in_window) > 0:
        yes_min = in_window["yes_price"].min()
        yes_max = in_window["yes_price"].max()
        console.print(f"  yes_price range during window: {yes_min} - {yes_max}")


if __name__ == "__main__":
    main()
