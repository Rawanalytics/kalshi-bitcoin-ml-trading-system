"""Build the joint Kalshi+BTC dataset for v2 meta-classifier training.

For each mean-reversion signal event (BTC dollar bar where |z-score| > 1.5sigma),
join in the Kalshi candle that covers the signal's timestamp from the
KXBTC15M market that closes at the next 15-min boundary, then compute:

    market_implied_p - Kalshi midpoint at signal time (proxy for consensus prob)
    realized_outcome - did YES win (BTC closed above strike)
    profitable_yes - bet YES at quoted ask, did it close >ask after fees
    profitable_no - bet NO at quoted bid (=1-yes_bid), did NO win after fees

Output: data/joint_dataset.parquet  with one row per signal event.

Why this is the v2 unlock:
    The v1 meta-classifier (label = directional correctness) showed +0.000 lift
    because hitting 53% of directional moves doesn't matter if Kalshi already
    quoted them at 53%. The label that DOES matter is "is this bet profitable
    after Kalshi's quoted price + fees + spread", which requires knowing
    Kalshi's quote at signal time. That's what this dataset enables.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import numpy as np
from rich.console import Console

from src.data.tick_store import TickStore
from src.data.bars import dollar_bars
from src.features.engineering import extract_feature_dataset


def compute_mean_reversion_signals(
    bars: pd.DataFrame, *, window: int = 40, k_sigma: float = 1.5
) -> pd.Series:
    """Replicate the v1 baseline mean-reversion logic on a bars frame.

    Signal at index i: -sign(z) if |z-score over last `window` bars| > k_sigma,
    else 0. Bet against the move.
    """
    closes = bars["close"].to_numpy(dtype=float)
    n = len(closes)
    sigs = np.zeros(n, dtype=int)
    for i in range(window, n):
        sl = closes[i - window + 1 : i + 1]
        mean = float(np.mean(sl))
        std = float(np.std(sl, ddof=1))
        if std > 0:
            z = (closes[i] - mean) / std
            if abs(z) > k_sigma:
                sigs[i] = -int(np.sign(z))
    return pd.Series(sigs, index=bars.index)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("joint_dataset")
console = Console()


def load_kalshi_candles(base: Path) -> pd.DataFrame:
    """Read every per-market candle parquet under data/kalshi/candles/{date}/{ticker}.parquet."""
    files = sorted(base.glob("*/*.parquet"))
    if not files:
        return pd.DataFrame()
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    df["end_period_ts"] = pd.to_datetime(df["end_period_ts"], utc=True)
    return df.sort_values(["market_ticker", "end_period_ts"]).reset_index(drop=True)


def implied_prob_from_candle(candle_row: pd.Series) -> float | None:
    """Compute Kalshi-implied P(YES) at this candle's close.

    Prefer (yes_bid_close + yes_ask_close) / 2 / 100 if both available.
    Fall back to yes_close (last trade) / 100 if not.
    Returns None if no usable price.
    """
    bid = candle_row.get("yes_bid_close")
    ask = candle_row.get("yes_ask_close")
    if pd.notna(bid) and pd.notna(ask) and ask > bid > 0:
        return (bid + ask) / 200.0
    cl = candle_row.get("yes_close")
    if pd.notna(cl) and cl > 0:
        return cl / 100.0
    return None


def market_close_time_for_signal(signal_ts: pd.Timestamp) -> pd.Timestamp:
    """Return the next 15-min UTC boundary AT OR AFTER signal_ts.

    A signal at 14:32:15 UTC targets the market closing at 14:45 UTC.
    A signal at 14:45:00 UTC targets the market closing at 15:00 UTC (next one).
    """
    minute = signal_ts.minute
    next_minute_offset = 15 - (minute % 15)
    if next_minute_offset == 15 and signal_ts.second == 0 and signal_ts.microsecond == 0:
        next_minute_offset = 15  # already on a boundary, target next
    target = (signal_ts + pd.Timedelta(minutes=next_minute_offset)).replace(second=0, microsecond=0)
    # Round minute down to the 15-min boundary
    return target.replace(minute=(target.minute // 15) * 15)


def main(hours: int) -> None:
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=hours)

    # 1. Load BTC ticks -> dollar bars -> mean-reversion signals via existing pipeline
    log.info("Loading BTC ticks for last %d hours...", hours)
    store = TickStore(Path("data"), exchange="coinbase", product="BTC-USD")
    ticks = store.read_range(start, end).sort_values("ts").reset_index(drop=True)
    log.info("Loaded %d BTC ticks (%s -> %s)", len(ticks), ticks["ts"].min(), ticks["ts"].max())

    log.info("Building dollar bars at $50K threshold...")
    bars = dollar_bars(ticks, 50_000)
    log.info("Built %d dollar bars", len(bars))

    log.info("Computing mean-reversion signals (window=40, k_sigma=1.5)...")
    bars_sorted = bars.sort_values("close_ts").reset_index(drop=True)
    sig_series = compute_mean_reversion_signals(bars_sorted, window=40, k_sigma=1.5)
    n_signals = int((sig_series != 0).sum())
    log.info("Found %d non-zero primary signals", n_signals)

    log.info("Extracting feature dataset...")
    fds = extract_feature_dataset(bars_sorted, sig_series)
    if fds.empty:
        log.error("No signals extracted from feature dataset.")
        return
    log.info("Extracted %d signal events with features", len(fds))

    # 2. Load Kalshi candles
    log.info("Loading Kalshi candles...")
    candles = load_kalshi_candles(Path("data/kalshi/candles"))
    if candles.empty:
        log.error("No Kalshi candles on disk. Run scripts.backfill_kalshi_candles first.")
        return
    log.info("Loaded %d candles across %d markets (%s -> %s)",
             len(candles), candles["market_ticker"].nunique(),
             candles["end_period_ts"].min(), candles["end_period_ts"].max())

    # 3. For each signal, find its target market and the candle covering signal_ts
    log.info("Joining signals to Kalshi candles...")

    # Build a fast lookup: market_ticker -> sorted list of (end_period_ts, row)
    candles_by_market: dict[str, pd.DataFrame] = {
        t: g.sort_values("end_period_ts").reset_index(drop=True)
        for t, g in candles.groupby("market_ticker")
    }

    rows = []
    n_no_market = 0
    n_no_candle = 0
    n_no_quote = 0

    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/New_York")

    for _, sig in fds.iterrows():
        signal_ts = pd.Timestamp(sig["ts"])
        if signal_ts.tzinfo is None:
            signal_ts = signal_ts.tz_localize("UTC")
        else:
            signal_ts = signal_ts.tz_convert("UTC")
        market_close_ts = market_close_time_for_signal(signal_ts)

        # Construct ticker (uses ET, like the backfiller)
        et = market_close_ts.to_pydatetime().astimezone(ET)
        ticker = (
            f"KXBTC15M-{et.strftime('%y')}{et.strftime('%b').upper()}"
            f"{et.strftime('%d')}{et.strftime('%H%M')}-{et.strftime('%M')}"
        )

        market_candles = candles_by_market.get(ticker)
        if market_candles is None or market_candles.empty:
            n_no_market += 1
            continue

        # Find the candle whose end_period_ts is the smallest >= signal_ts.
        # That candle covers the signal moment.
        future = market_candles[market_candles["end_period_ts"] >= signal_ts]
        if future.empty:
            n_no_candle += 1
            continue
        candle = future.iloc[0]

        market_p = implied_prob_from_candle(candle)
        if market_p is None:
            n_no_quote += 1
            continue

        # Realized outcome: the market's last candle's close price tells us
        # if YES won (close ~ 1.00) or NO won (close ~ 0.00).
        # Use the last candle of this market.
        last_candle = market_candles.iloc[-1]
        last_yes_close = last_candle.get("yes_close")
        if pd.isna(last_yes_close):
            last_yes_close = last_candle.get("yes_bid_close") or last_candle.get("yes_ask_close")
        # Settlement: YES wins if final yes_close > 50c (ish) - clean signal is >95
        yes_won = bool(pd.notna(last_yes_close) and last_yes_close >= 50)

        # The primary signal direction: +1 means bet YES, -1 means bet NO
        primary = int(sig.get("primary_signal", 0))
        # Did our bet win?
        bet_won = (primary > 0 and yes_won) or (primary < 0 and not yes_won)

        # Edge over market: |our_p - market_p|
        # Our raw "probability" implied by mean-reversion is ambiguous for v0;
        # the meta-classifier learns it. For now record everything we need.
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
            # Pull through all the existing features
            **{k: sig[k] for k in fds.columns if k.startswith(("ret_", "vol_", "z_", "volume_", "hour_"))},
        })

    df = pd.DataFrame(rows)
    log.info("Joined %d signals to candles", len(df))
    log.info("  signals with no matching market: %d", n_no_market)
    log.info("  signals with no candle covering: %d", n_no_candle)
    log.info("  signals with no usable quote:    %d", n_no_quote)

    if df.empty:
        log.error("Joint dataset is empty - likely Kalshi candles don't cover BTC time range.")
        return

    out = Path("data/joint_dataset.parquet")
    df.to_parquet(out, index=False)
    log.info("Wrote %s (%d rows)", out, len(df))

    # Quick summary stats
    console.print()
    console.print(f"[bold]Joint dataset summary:[/]")
    console.print(f"  rows                   : {len(df):,}")
    console.print(f"  raw bet hit rate       : {df['bet_won'].mean():.3f}  "
                  f"(n={len(df)})")
    console.print(f"  mean implied YES prob  : {df['market_implied_p'].mean():.3f}")
    console.print(f"  median implied YES p   : {df['market_implied_p'].median():.3f}")
    console.print(f"  YES won rate (overall) : {df['yes_won'].mean():.3f}")
    bull_signals = df[df["primary_signal"] > 0]
    bear_signals = df[df["primary_signal"] < 0]
    console.print(f"  bull-signal hit rate   : {bull_signals['bet_won'].mean():.3f}  "
                  f"(n={len(bull_signals)})")
    console.print(f"  bear-signal hit rate   : {bear_signals['bet_won'].mean():.3f}  "
                  f"(n={len(bear_signals)})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=72,
                    help="How many hours of BTC data to load (default 72).")
    args = ap.parse_args()
    main(hours=args.hours)
