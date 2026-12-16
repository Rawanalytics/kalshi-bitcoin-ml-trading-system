"""Run the actual precompute_tb_outcomes() on a tiny synthetic val set and
inspect what comes out. This isolates the precompute bug from training time
since we don't need to retrain anything to test it.

Builds a 100-row val_df from the first 100 actual Kalshi trades across a few
markets, runs precompute, prints exit reason distribution and pnl stats.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from scripts.train_mispricing_v2 import (
    TBConfig,
    parse_close_ts_from_ticker,
    preload_market_trades,
    precompute_tb_outcomes,
)

ET = ZoneInfo("America/New_York")


def main():
    print("Loading market trades into memory...")
    market_trades = preload_market_trades(Path("data/kalshi/trades"))
    print(f"  {len(market_trades)} markets loaded\n")

    # Pick 5 markets with healthy trade counts and load 20 entries each
    rng = np.random.default_rng(42)
    eligible = [(t, len(df)) for t, df in market_trades.items() if df is not None and len(df) > 100]
    sample_tickers = rng.choice([t for t, n in eligible], size=5, replace=False)

    rows = []
    for ticker in sample_tickers:
        td = market_trades[ticker]
        close_ts = parse_close_ts_from_ticker(ticker)
        if close_ts is None:
            continue
        # Take 20 trades from middle of life
        n_take = min(20, len(td))
        idxs = np.linspace(0, len(td) - 1, n_take, dtype=int)
        for k in idxs:
            entry_ts = pd.Timestamp(td["ts"].iloc[k])
            entry_yes = int(td["yes_price"].iloc[k])
            # Skip last 30s of contract life
            if entry_ts > close_ts - pd.Timedelta(seconds=30):
                continue
            rows.append({
                "signal_ts": entry_ts,
                "market_ticker": ticker,
                "market_close_ts": close_ts,
                "entry_yes": entry_yes,
                "yes_won": bool(int(td["yes_price"].iloc[-1]) >= 50),  # rough proxy
                "predicted_P_no": 0.5,  # not used by precompute
                "market_implied_P_no": (100 - entry_yes) / 100,  # not used
            })

    val_df = pd.DataFrame(rows)
    print(f"Built synthetic val_df: {len(val_df)} rows")
    print(f"  signal_ts dtype: {val_df['signal_ts'].dtype}")
    print(f"  market_close_ts dtype: {val_df['market_close_ts'].dtype}")
    print(f"  market_ticker dtype: {val_df['market_ticker'].dtype}")
    print(f"  unique markets in val: {val_df['market_ticker'].nunique()}")
    print(f"  in market_trades?:    {val_df['market_ticker'].isin(market_trades.keys()).sum()} / {len(val_df)}")

    tb_configs = [
        ("tight,2min", TBConfig(tp_cents=2.0, sl_cents=2.0, time_cap_min=2.0)),
        ("HTS-ish",    TBConfig(tp_cents=99.0, sl_cents=99.0, time_cap_min=15.0)),
    ]

    print("\nRunning precompute_tb_outcomes...")
    out = precompute_tb_outcomes(val_df, market_trades, tb_configs)
    print("Done.\n")

    for tb_idx, (cfg_name, cfg) in enumerate(tb_configs):
        for side in ["no", "yes"]:
            pnl_arr, reason_arr, hold_arr = out[(side, tb_idx)]
            print(f"=== {cfg_name} | side={side} ===")
            print(f"  total rows: {len(pnl_arr)}")
            print(f"  NaN count:  {np.isnan(pnl_arr).sum()}")
            print(f"  filled:     {(~np.isnan(pnl_arr)).sum()}")
            if (~np.isnan(pnl_arr)).any():
                pnl_filled = pnl_arr[~np.isnan(pnl_arr)]
                hold_filled = hold_arr[~np.isnan(hold_arr)]
                reason_filled = reason_arr[~np.isnan(pnl_arr)]
                print(f"  pnl mean:   {pnl_filled.mean():+.2f}")
                print(f"  pnl range:  [{pnl_filled.min():+.2f}, {pnl_filled.max():+.2f}]")
                print(f"  hold mean:  {hold_filled.mean():+.2f} min")
                print(f"  hold range: [{hold_filled.min():+.2f}, {hold_filled.max():+.2f}]")
                er = pd.Series(reason_filled).value_counts()
                for reason, count in er.items():
                    print(f"  reason '{reason}': {count}")
            print()


if __name__ == "__main__":
    main()
