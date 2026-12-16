"""Targeted diagnostic: find why TB simulation reports 100% settle on every config.

Hypotheses to check:
  A. start_idx >= end_idx always (no subsequent trades found after entry)
  B. cur_pnl never reaches TP/SL thresholds
  C. cap_ns >= close_ns always (time barrier never fires)
  D. Some tz/timestamp comparison bug giving negative time deltas

This script picks 5 random KXBTC15M markets from disk, picks 5 random trades
within each (= 25 entry samples), and traces what would happen with a tight
2-min TB config. Prints every intermediate value so we can spot the bug.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ET = ZoneInfo("America/New_York")


def parse_close_ts_from_ticker(ticker: str) -> pd.Timestamp | None:
    try:
        body = ticker.split("-")[1]
        yy = "20" + body[:2]
        mmm = body[2:5]
        dd = body[5:7]
        hh = body[7:9]
        mm = body[9:11]
        et_dt = datetime.strptime(f"{yy}{mmm}{dd}{hh}{mm}", "%Y%b%d%H%M")
        et_aware = et_dt.replace(tzinfo=ET)
        return pd.Timestamp(et_aware).tz_convert("UTC")
    except Exception:
        return None


def main():
    trades_base = Path("data/kalshi/trades")
    files = sorted(trades_base.glob("*/*.parquet"))
    print(f"Found {len(files)} trade files. Sampling 5 markets...\n")

    rng = np.random.default_rng(42)
    sample_files = rng.choice(files, size=min(5, len(files)), replace=False)

    NS_PER_MIN = 60_000_000_000
    time_cap_min = 2.0
    tp_cents = 2.0
    sl_cents = 2.0
    fee_cents = 3.0

    for f in sample_files:
        ticker = f.stem
        close_ts = parse_close_ts_from_ticker(ticker)
        print(f"=== Market: {ticker} ===")
        print(f"   parsed close_ts (UTC): {close_ts}")
        if close_ts is None:
            print("   [skip: bad ticker]\n")
            continue

        df = pd.read_parquet(f, columns=["ts", "yes_price"])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df.sort_values("ts").reset_index(drop=True)
        print(f"   trades: {len(df)}, ts range: {df['ts'].min()} -> {df['ts'].max()}")
        if df.empty:
            print()
            continue

        # Filter to trades within (close - 15min, close - 30s) - same as build_dataset
        open_ts = close_ts - pd.Timedelta(minutes=15)
        in_life = df[
            (df["ts"] >= open_ts)
            & (df["ts"] <= close_ts - pd.Timedelta(seconds=30))
        ].reset_index(drop=True)
        print(f"   in-life trades (open, close-30s): {len(in_life)}")
        if in_life.empty:
            print()
            continue

        # Build int64 ns arrays for full df (what precompute uses)
        ts_ns = pd.DatetimeIndex(df["ts"]).asi8
        yp = df["yes_price"].to_numpy(dtype=float)
        close_ns = pd.Timestamp(close_ts).value  # int64 ns

        # Pick up to 3 random trades from in_life as "entries"
        n_pick = min(3, len(in_life))
        pick = rng.choice(len(in_life), size=n_pick, replace=False)
        for k in sorted(pick):
            entry_ts = in_life["ts"].iloc[k]
            entry_yes = in_life["yes_price"].iloc[k]
            entry_ns = pd.Timestamp(entry_ts).value
            cap_ns = entry_ns + int(time_cap_min * NS_PER_MIN)
            cutoff_ns = min(cap_ns, close_ns)

            print(f"   --- Entry sample (k={k}): ---")
            print(f"      entry_ts:        {entry_ts}")
            print(f"      entry_ns:        {entry_ns}")
            print(f"      close_ns:        {close_ns}")
            print(f"      close - entry:   {(close_ns - entry_ns) / NS_PER_MIN:+.2f} min")
            print(f"      cap_ns:          {cap_ns}")
            print(f"      cap - entry:     {(cap_ns - entry_ns) / NS_PER_MIN:+.2f} min")
            print(f"      cap < close ?    {cap_ns < close_ns}")
            print(f"      cutoff_ns:       {cutoff_ns}")
            print(f"      entry_yes:       {entry_yes}")

            start_idx = int(np.searchsorted(ts_ns, entry_ns, side="right"))
            end_idx = int(np.searchsorted(ts_ns, cutoff_ns, side="right"))
            print(f"      start_idx:       {start_idx}")
            print(f"      end_idx:         {end_idx}")
            print(f"      subsequent count: {end_idx - start_idx}")

            if end_idx > start_idx:
                sub_yp = yp[start_idx:end_idx]
                sub_ts = ts_ns[start_idx:end_idx]
                # NO side
                no_entry_value = 100.0 - float(entry_yes)
                no_cur_value = 100.0 - sub_yp
                no_cur_pnl = no_cur_value - no_entry_value
                # YES side
                yes_entry_value = float(entry_yes)
                yes_cur_value = sub_yp.copy()
                yes_cur_pnl = yes_cur_value - yes_entry_value
                print(f"      sub_yp range:    [{sub_yp.min():.0f}, {sub_yp.max():.0f}]")
                print(f"      NO  cur_pnl range: [{no_cur_pnl.min():+.1f}, {no_cur_pnl.max():+.1f}]")
                print(f"      YES cur_pnl range: [{yes_cur_pnl.min():+.1f}, {yes_cur_pnl.max():+.1f}]")
                no_tp_hits = (no_cur_pnl >= tp_cents).sum()
                no_sl_hits = (no_cur_pnl <= -sl_cents).sum()
                yes_tp_hits = (yes_cur_pnl >= tp_cents).sum()
                yes_sl_hits = (yes_cur_pnl <= -sl_cents).sum()
                print(f"      NO  TP hits: {no_tp_hits}, NO  SL hits: {no_sl_hits}")
                print(f"      YES TP hits: {yes_tp_hits}, YES SL hits: {yes_sl_hits}")
            else:
                print(f"      [no subsequent trades - would fall through to settle/time]")
        print()


if __name__ == "__main__":
    main()
