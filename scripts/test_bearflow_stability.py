"""Rolling 1-day stability test for the bear-flow signal.

Splits 7 days of data into seven 1-day windows. For each window, computes:
  - n bear-flow signal events
  - bear-flow NO-side edge over Kalshi
  - blanket NO edge over Kalshi (period-bias baseline)
  - marginal edge (signal - blanket)

If edge is consistent across days -> robust signal.
If edge is concentrated in 1-2 specific days -> period artifact.
"""

from __future__ import annotations

import argparse
import logging
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from src.data.tick_store import TickStore
from src.data.bars import dollar_bars
from src.features.order_flow import flow_zscore_at_bars, compute_flow_signals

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


def load_kalshi() -> dict[str, pd.DataFrame]:
    files = sorted(Path("data/kalshi/candles").glob("*/*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["end_period_ts"] = pd.to_datetime(df["end_period_ts"], utc=True)
    return {t: g.sort_values("end_period_ts").reset_index(drop=True)
            for t, g in df.groupby("market_ticker")}


def implied_p(c: pd.Series) -> float | None:
    bid = c.get("yes_bid_close")
    ask = c.get("yes_ask_close")
    if pd.notna(bid) and pd.notna(ask) and ask > bid > 0:
        return (bid + ask) / 200.0
    cl = c.get("yes_close")
    return cl / 100.0 if pd.notna(cl) and cl > 0 else None


def analyze_window(start: pd.Timestamp, end: pd.Timestamp, threshold: float,
                   window_s: int, candles_by_market: dict) -> dict:
    """Run full bear-flow + blanket NO analysis on a single 24h window."""
    store = TickStore(Path("data"), exchange="coinbase", product="BTC-USD")
    ticks = store.read_range(start, end).sort_values("ts").reset_index(drop=True)
    if len(ticks) < 1000:
        return {"day": start.strftime("%Y-%m-%d"), "n_signals": 0,
                "bear_n": 0, "bear_edge": np.nan,
                "blanket_n": 0, "blanket_edge": np.nan,
                "marginal_edge": np.nan, "btc_drift": np.nan}

    bars = dollar_bars(ticks, 50_000)
    if len(bars) < 200:
        return {"day": start.strftime("%Y-%m-%d"), "n_signals": 0,
                "bear_n": 0, "bear_edge": np.nan,
                "blanket_n": 0, "blanket_edge": np.nan,
                "marginal_edge": np.nan, "btc_drift": np.nan}

    flow_z = flow_zscore_at_bars(ticks, bars, window_s=window_s, rolling_bars=200)
    sigs = compute_flow_signals(flow_z, threshold=threshold)
    bars_sorted = bars.sort_values("close_ts").reset_index(drop=True)
    sigs_aligned = sigs.reindex(bars_sorted.index).fillna(0).astype(int)

    # Bear-flow events analysis
    bear_rows = []
    for i, sig in enumerate(sigs_aligned.values):
        if sig != -1:
            continue
        signal_ts = pd.Timestamp(bars_sorted["close_ts"].iloc[i])
        if signal_ts.tzinfo is None:
            signal_ts = signal_ts.tz_localize("UTC")
        market_close = market_close_for_signal(signal_ts)
        ticker = construct_ticker(market_close)
        mc = candles_by_market.get(ticker)
        if mc is None or mc.empty:
            continue
        future = mc[mc["end_period_ts"] >= signal_ts]
        if future.empty:
            continue
        candle = future.iloc[0]
        market_p = implied_p(candle)
        if market_p is None:
            continue
        last = mc.iloc[-1]
        last_yes = last.get("yes_close")
        if pd.isna(last_yes):
            last_yes = last.get("yes_bid_close") or last.get("yes_ask_close")
        if pd.isna(last_yes):
            continue
        yes_won = bool(last_yes >= 50)
        bear_rows.append({"market_p": market_p, "yes_won": yes_won})

    bear_df = pd.DataFrame(bear_rows)
    bear_n = len(bear_df)
    if bear_n > 0:
        no_hit_rate = (~bear_df["yes_won"]).mean()
        kalshi_no = (1 - bear_df["market_p"]).mean()
        bear_edge = (no_hit_rate - kalshi_no) * 100
    else:
        bear_edge = np.nan

    # Blanket NO across all markets that closed in window
    blanket_rows = []
    for ticker, mc in candles_by_market.items():
        market_close = mc["end_period_ts"].max()
        if market_close < start or market_close > end:
            continue
        market_open = market_close - pd.Timedelta(minutes=15)
        ref_ts = market_open + pd.Timedelta(minutes=7)
        future = mc[mc["end_period_ts"] >= ref_ts]
        if future.empty:
            continue
        ref = future.iloc[0]
        market_p = implied_p(ref)
        if market_p is None:
            continue
        last = mc.iloc[-1]
        last_yes = last.get("yes_close")
        if pd.isna(last_yes):
            last_yes = last.get("yes_bid_close") or last.get("yes_ask_close")
        if pd.isna(last_yes):
            continue
        yes_won = bool(last_yes >= 50)
        blanket_rows.append({"market_p": market_p, "yes_won": yes_won})

    blanket_df = pd.DataFrame(blanket_rows)
    blanket_n = len(blanket_df)
    if blanket_n > 0:
        no_rate_b = (~blanket_df["yes_won"]).mean()
        kalshi_no_b = (1 - blanket_df["market_p"]).mean()
        blanket_edge = (no_rate_b - kalshi_no_b) * 100
    else:
        blanket_edge = np.nan

    # BTC drift in the window
    btc_drift_pct = (bars_sorted["close"].iloc[-1] / bars_sorted["close"].iloc[0] - 1) * 100

    return {
        "day": start.strftime("%Y-%m-%d"),
        "n_signals": int((sigs_aligned != 0).sum()),
        "bear_n": bear_n,
        "bear_edge": bear_edge,
        "blanket_n": blanket_n,
        "blanket_edge": blanket_edge,
        "marginal_edge": (bear_edge - blanket_edge) if not np.isnan(bear_edge) else np.nan,
        "btc_drift": btc_drift_pct,
    }


def main(threshold: float, window_s: int) -> None:
    candles_by_market = load_kalshi()
    console.print(f"[bold]Rolling 1-day windows from Apr 25 -> May 2 (7 days)[/]")
    console.print(f"[dim]Bear-flow at |z|>{threshold}, window={window_s}s[/]\n")

    results = []
    end_now = pd.Timestamp.now(tz="UTC").floor("D")
    for d in range(7):
        # day d back from now-floor
        win_end = end_now - pd.Timedelta(days=d)
        win_start = win_end - pd.Timedelta(days=1)
        if win_start < pd.Timestamp("2026-04-25", tz="UTC"):
            break
        results.append(analyze_window(win_start, win_end, threshold, window_s, candles_by_market))

    # Reverse so oldest day first
    results = list(reversed(results))

    t = Table()
    t.add_column("day")
    t.add_column("BTC drift")
    t.add_column("bear-flow n")
    t.add_column("bear edge")
    t.add_column("blanket n")
    t.add_column("blanket edge")
    t.add_column("MARGINAL")
    for r in results:
        t.add_row(
            r["day"],
            f"{r['btc_drift']:+.2f}%" if not np.isnan(r["btc_drift"]) else "-",
            f"{r['bear_n']}",
            f"{r['bear_edge']:+.1f}pp" if not np.isnan(r["bear_edge"]) else "-",
            f"{r['blanket_n']}",
            f"{r['blanket_edge']:+.1f}pp" if not np.isnan(r["blanket_edge"]) else "-",
            f"{r['marginal_edge']:+.1f}pp" if not np.isnan(r["marginal_edge"]) else "-",
        )
    console.print(t)

    # Aggregates
    bear_n_total = sum(r["bear_n"] for r in results)
    bear_weighted = sum(r["bear_edge"] * r["bear_n"] for r in results
                        if not np.isnan(r["bear_edge"])) / max(bear_n_total, 1)
    blanket_n_total = sum(r["blanket_n"] for r in results)
    blanket_weighted = sum(r["blanket_edge"] * r["blanket_n"] for r in results
                           if not np.isnan(r["blanket_edge"])) / max(blanket_n_total, 1)
    console.print()
    console.print(f"[bold]7-day weighted aggregates:[/]")
    console.print(f"  bear-flow:   total n={bear_n_total}, weighted edge={bear_weighted:+.1f}pp")
    console.print(f"  blanket NO:  total n={blanket_n_total}, weighted edge={blanket_weighted:+.1f}pp")
    console.print(f"  MARGINAL:    {bear_weighted - blanket_weighted:+.1f}pp")

    # Stability check
    valid_marginals = [r["marginal_edge"] for r in results if not np.isnan(r["marginal_edge"])]
    pos_days = sum(1 for m in valid_marginals if m > 0)
    console.print()
    console.print(f"[bold]Stability:[/]")
    console.print(f"  days with positive marginal edge: {pos_days}/{len(valid_marginals)}")
    if valid_marginals:
        console.print(f"  marginal edge std across days: {np.std(valid_marginals):.1f}pp")
        console.print(f"  marginal edge range:  [{min(valid_marginals):+.1f}pp, {max(valid_marginals):+.1f}pp]")

    console.print(
        f"\n[dim]Robust signal: marginal edge positive on 5+/7 days, std < 5pp.\n"
        f"Period artifact: marginal concentrated on 1-2 days, std > 8pp.[/]"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=3.0)
    ap.add_argument("--window-s", type=int, default=60)
    args = ap.parse_args()
    main(threshold=args.threshold, window_s=args.window_s)
