"""Build joint dataset using ORDER-FLOW signal as primary instead of mean-reversion.

Same downstream pipeline as scripts/build_joint_dataset.py:
  - load BTC ticks -> dollar bars
  - generate primary signals from a flow z-score (bet WITH the flow direction)
  - join each signal event to the Kalshi market closing in the next 15 min
  - compute realized outcome and edge over Kalshi quote
  - write data/joint_dataset_orderflow.parquet

Then run scripts/analyze_joint.py with the new file (or rerun this with the
existing file path if you want to overwrite).

Usage:
    python -m scripts.build_joint_orderflow --hours 72 --window-s 60 --threshold 1.5
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from rich.console import Console

from src.data.tick_store import TickStore
from src.data.bars import dollar_bars
from src.features.order_flow import flow_zscore_at_bars, compute_flow_signals
from src.features.engineering import extract_feature_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("orderflow_joint")
console = Console()


ET = ZoneInfo("America/New_York")


def market_close_time_for_signal(signal_ts: pd.Timestamp) -> pd.Timestamp:
    """Round signal_ts UP to the next 15-min UTC boundary."""
    minute = signal_ts.minute
    next_offset = 15 - (minute % 15)
    if next_offset == 15 and signal_ts.second == 0 and signal_ts.microsecond == 0:
        next_offset = 15
    target = (signal_ts + pd.Timedelta(minutes=next_offset)).replace(second=0, microsecond=0)
    return target.replace(minute=(target.minute // 15) * 15)


def load_kalshi_candles(base: Path) -> pd.DataFrame:
    files = sorted(base.glob("*/*.parquet"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["end_period_ts"] = pd.to_datetime(df["end_period_ts"], utc=True)
    return df.sort_values(["market_ticker", "end_period_ts"]).reset_index(drop=True)


def implied_prob_from_candle(c: pd.Series) -> float | None:
    bid = c.get("yes_bid_close")
    ask = c.get("yes_ask_close")
    if pd.notna(bid) and pd.notna(ask) and ask > bid > 0:
        return (bid + ask) / 200.0
    cl = c.get("yes_close")
    if pd.notna(cl) and cl > 0:
        return cl / 100.0
    return None


def main(hours: int, window_s: int, threshold: float, rolling_bars: int,
         skip_recent_hours: int = 0, output_suffix: str = "") -> None:
    end_now = pd.Timestamp.now(tz="UTC")
    end = end_now - pd.Timedelta(hours=skip_recent_hours)
    start = end - pd.Timedelta(hours=hours)
    log.info("Window: %s -> %s (skipping last %dh)", start, end, skip_recent_hours)

    log.info("Loading BTC ticks...")
    store = TickStore(Path("data"), exchange="coinbase", product="BTC-USD")
    ticks = store.read_range(start, end).sort_values("ts").reset_index(drop=True)
    log.info("Loaded %d BTC ticks (%s -> %s)", len(ticks), ticks["ts"].min(), ticks["ts"].max())

    log.info("Building dollar bars at $50K...")
    bars = dollar_bars(ticks, 50_000)
    log.info("Built %d bars", len(bars))

    log.info("Computing %ds signed-flow z-score over %d-bar trailing window...", window_s, rolling_bars)
    flow_z = flow_zscore_at_bars(ticks, bars, window_s=window_s, rolling_bars=rolling_bars)

    log.info("Generating flow signals at |z| > %.2f...", threshold)
    sig_series = compute_flow_signals(flow_z, threshold=threshold)
    n_signals = int((sig_series != 0).sum())
    log.info("Found %d non-zero flow signals (%.1f%% of bars)",
             n_signals, 100 * n_signals / max(len(bars), 1))

    if n_signals < 100:
        log.error("Too few signals - try a lower threshold or shorter rolling_bars window.")
        return

    log.info("Extracting feature dataset (uses same 13 features + flow signal as primary_signal)...")
    bars_sorted = bars.sort_values("close_ts").reset_index(drop=True)
    sig_aligned = sig_series.reindex(bars_sorted.index).fillna(0).astype(int)
    fds = extract_feature_dataset(bars_sorted, sig_aligned)
    log.info("Extracted %d feature rows (post min-history filter)", len(fds))

    if fds.empty:
        log.error("No feature rows after filtering.")
        return

    # Now join to Kalshi candles
    log.info("Loading Kalshi candles...")
    candles = load_kalshi_candles(Path("data/kalshi/candles"))
    if candles.empty:
        log.error("No Kalshi candles. Run scripts.backfill_kalshi_candles first.")
        return
    log.info("Loaded %d candles across %d markets", len(candles), candles["market_ticker"].nunique())

    candles_by_market = {
        t: g.sort_values("end_period_ts").reset_index(drop=True)
        for t, g in candles.groupby("market_ticker")
    }

    log.info("Joining flow signals to Kalshi candles...")
    rows = []
    n_no_market = 0
    n_no_candle = 0
    n_no_quote = 0

    for _, sig in fds.iterrows():
        signal_ts = pd.Timestamp(sig["ts"])
        if signal_ts.tzinfo is None:
            signal_ts = signal_ts.tz_localize("UTC")
        else:
            signal_ts = signal_ts.tz_convert("UTC")
        market_close_ts = market_close_time_for_signal(signal_ts)
        et = market_close_ts.to_pydatetime().astimezone(ET)
        ticker = (
            f"KXBTC15M-{et.strftime('%y')}{et.strftime('%b').upper()}"
            f"{et.strftime('%d')}{et.strftime('%H%M')}-{et.strftime('%M')}"
        )

        market_candles = candles_by_market.get(ticker)
        if market_candles is None or market_candles.empty:
            n_no_market += 1
            continue

        future = market_candles[market_candles["end_period_ts"] >= signal_ts]
        if future.empty:
            n_no_candle += 1
            continue
        candle = future.iloc[0]

        market_p = implied_prob_from_candle(candle)
        if market_p is None:
            n_no_quote += 1
            continue

        last_candle = market_candles.iloc[-1]
        last_yes_close = last_candle.get("yes_close")
        if pd.isna(last_yes_close):
            last_yes_close = last_candle.get("yes_bid_close") or last_candle.get("yes_ask_close")
        yes_won = bool(pd.notna(last_yes_close) and last_yes_close >= 50)

        primary = int(sig.get("primary_signal", 0))
        bet_won = (primary > 0 and yes_won) or (primary < 0 and not yes_won)

        rows.append({
            "signal_ts": signal_ts,
            "market_ticker": ticker,
            "market_close_ts": market_close_ts,
            "primary_signal": primary,
            "market_implied_p": market_p,
            "yes_bid_close": candle.get("yes_bid_close"),
            "yes_ask_close": candle.get("yes_ask_close"),
            "yes_volume": candle.get("volume"),
            "final_yes_close": last_yes_close,
            "yes_won": yes_won,
            "bet_won": bet_won,
            **{k: sig[k] for k in fds.columns if k.startswith(("ret_", "vol_", "z_", "volume_", "hour_"))},
        })

    df = pd.DataFrame(rows)
    log.info("Joined %d signals", len(df))
    log.info("  no matching market: %d", n_no_market)
    log.info("  no candle covering: %d", n_no_candle)
    log.info("  no usable quote:    %d", n_no_quote)

    if df.empty:
        log.error("Joint dataset empty.")
        return

    out_name = "joint_dataset_orderflow"
    if output_suffix:
        out_name += f"_{output_suffix}"
    out = Path(f"data/{out_name}.parquet")
    df.to_parquet(out, index=False)
    log.info("Wrote %s (%d rows)", out, len(df))

    console.print()
    console.print(f"[bold]Order-flow joint dataset summary:[/]")
    console.print(f"  rows                  : {len(df):,}")
    console.print(f"  raw bet hit rate      : {df['bet_won'].mean():.3f}  (n={len(df)})")
    console.print(f"  mean implied YES prob : {df['market_implied_p'].mean():.3f}")
    console.print(f"  YES won rate overall  : {df['yes_won'].mean():.3f}")
    bull = df[df["primary_signal"] > 0]
    bear = df[df["primary_signal"] < 0]
    console.print(f"  bull-flow hit rate    : {bull['bet_won'].mean():.3f}  (n={len(bull)})")
    console.print(f"  bear-flow hit rate    : {bear['bet_won'].mean():.3f}  (n={len(bear)})")

    # Edge vs Kalshi (the actual monetization test)
    p_yes_given_bull = bull["yes_won"].mean()
    p_yes_given_bear = bear["yes_won"].mean()
    avg_p_market_bull = bull["market_implied_p"].mean()
    avg_p_market_bear = bear["market_implied_p"].mean()
    console.print()
    console.print(f"[bold]Edge over Kalshi (the monetization test):[/]")
    console.print(f"  bull-flow setups: our P(YES)={p_yes_given_bull:.3f}, "
                  f"Kalshi P(YES)={avg_p_market_bull:.3f}, "
                  f"edge={(p_yes_given_bull - avg_p_market_bull)*100:+.1f}pp  (n={len(bull)})")
    console.print(f"  bear-flow setups: our P(YES)={p_yes_given_bear:.3f}, "
                  f"Kalshi P(YES)={avg_p_market_bear:.3f}, "
                  f"edge={(p_yes_given_bear - avg_p_market_bear)*100:+.1f}pp  (n={len(bear)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=72)
    ap.add_argument("--window-s", type=int, default=60,
                    help="seconds of trailing flow to integrate (60 = align with BRTI)")
    ap.add_argument("--threshold", type=float, default=1.5,
                    help="|z| threshold to fire a signal")
    ap.add_argument("--rolling-bars", type=int, default=200,
                    help="bars of trailing distribution for z-scoring")
    ap.add_argument("--skip-recent-hours", type=int, default=0,
                    help="skip the last N hours of data (for out-of-sample testing)")
    ap.add_argument("--output-suffix", type=str, default="",
                    help="appended to output filename, e.g. 'oos' -> joint_dataset_orderflow_oos.parquet")
    args = ap.parse_args()
    main(hours=args.hours, window_s=args.window_s,
         threshold=args.threshold, rolling_bars=args.rolling_bars,
         skip_recent_hours=args.skip_recent_hours,
         output_suffix=args.output_suffix)
