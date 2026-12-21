"""Test hand-crafted regime filters as alternatives to a trained meta-classifier.

The v2 LightGBM identified btc_drift_4h, btc_drift_1h, range_pct_24h as top features
but couldn't generalize across train/val regimes due to data scarcity. This script
tests explicit rules built on those same features:

  Rule A: only trade when btc_drift_4h < -0.5% (recent downtrend)
  Rule B: only trade when btc_drift_1h < -0.3%
  Rule C: only trade when range_pct_24h < 0.4 (price near 24h low)
  Rule D: only trade during US session (UTC 13:00-22:00)
  Rule E: only trade when ANY two of A/B/C/D agree
  Rule F: combination heuristic - A AND C (downtrend + low end of range)

For each rule, report: signals kept, hit rate, avg PnL, vs unfiltered baseline.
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
from src.features.regime import compute_regime_features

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
    df = pd.read_parquet(files[0])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    after = df[df["ts"] >= signal_ts]
    if after.empty:
        return None
    return int(after.iloc[0]["yes_price"])


def main(hours: int) -> None:
    console.print("[bold]Loading data + signals + regime features...[/]")
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=hours)
    store = TickStore(Path("data"), exchange="coinbase", product="BTC-USD")
    ticks = store.read_range(start, end).sort_values("ts").reset_index(drop=True)
    bars = dollar_bars(ticks, 50_000)
    bars_sorted = bars.sort_values("close_ts").reset_index(drop=True)

    flow_z = flow_zscore_at_bars(ticks, bars_sorted, window_s=60, rolling_bars=200)
    sigs = compute_flow_signals(flow_z, threshold=3.0)
    bear_idx = np.where(sigs.to_numpy() == -1)[0]
    regime_df = compute_regime_features(bars_sorted)

    candles_by_market = load_kalshi_candles(Path("data/kalshi/candles"))
    trades_base = Path("data/kalshi/trades")

    rows = []
    for i in bear_idx:
        if i < 60:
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

        regime = regime_df.iloc[int(i)]
        no_entry = 100.0 - entry_yes
        no_payoff = 100.0 if not yes_won else 0.0
        pnl_net = no_payoff - no_entry - 3.0

        rows.append({
            "signal_ts": signal_ts,
            "yes_won": yes_won,
            "label": int(not yes_won),
            "pnl_net": pnl_net,
            "btc_drift_1h": regime["btc_drift_1h"],
            "btc_drift_4h": regime["btc_drift_4h"],
            "range_pct_24h": regime["range_pct_24h"],
            "is_us_session": regime["is_us_session"],
            "vol_regime": regime["vol_regime"],
        })
    df = pd.DataFrame(rows)
    console.print(f"  {len(df)} signals\n")

    base_pnl = df["pnl_net"].mean()
    base_hr = df["label"].mean()
    console.print(f"[bold]Unfiltered baseline:[/] PnL={base_pnl:+.2f}c, hit rate={base_hr:.3f}, n={len(df)}")

    rules = {
        "A: drift_4h < -0.5%":     df["btc_drift_4h"] < -0.005,
        "A2: drift_4h < -0.3%":    df["btc_drift_4h"] < -0.003,
        "B: drift_1h < -0.3%":     df["btc_drift_1h"] < -0.003,
        "C: range_pct < 0.4":      df["range_pct_24h"] < 0.4,
        "C2: range_pct < 0.3":     df["range_pct_24h"] < 0.3,
        "D: US session":           df["is_us_session"] == 1,
        "D2: NOT US session":      df["is_us_session"] == 0,
        "vol_regime > 1":          df["vol_regime"] > 1.0,
        "vol_regime > 1.3":        df["vol_regime"] > 1.3,
        "A AND C: drift+near-low": (df["btc_drift_4h"] < -0.005) & (df["range_pct_24h"] < 0.4),
        "A OR C":                  (df["btc_drift_4h"] < -0.005) | (df["range_pct_24h"] < 0.4),
        "A AND vol>1":             (df["btc_drift_4h"] < -0.005) & (df["vol_regime"] > 1.0),
    }

    console.print(f"\n[bold]Hand-crafted regime filter results:[/]")
    t = Table()
    t.add_column("rule")
    t.add_column("n kept")
    t.add_column("% kept")
    t.add_column("hit rate")
    t.add_column("avg PnL (c)")
    t.add_column("vs base")
    t.add_column("total PnL (c)")
    for name, mask in rules.items():
        kept = df[mask]
        n_keep = len(kept)
        if n_keep == 0:
            continue
        hr = kept["label"].mean()
        pnl = kept["pnl_net"].mean()
        t.add_row(
            name,
            f"{n_keep}",
            f"{100*n_keep/len(df):.0f}%",
            f"{hr:.3f}",
            f"{pnl:+.2f}",
            f"{pnl - base_pnl:+.2f}",
            f"{kept['pnl_net'].sum():+,.0f}",
        )
    console.print(t)
    console.print(
        f"\n[dim]A rule that improves PnL by 2c+ while keeping >40% of signals "
        f"is meaningful. Beware: with 7 days of data, anything that filters to "
        f"<20% of signals could be noise.[/]"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=168)
    args = ap.parse_args()
    main(hours=args.hours)
