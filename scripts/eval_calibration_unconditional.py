#!/usr/bin/env python3
"""UNCONDITIONAL market calibration: across ALL cached markets (not just ones we
bet), does the market's own consensus price misprice NO?

For each market we take the YES mid price (yes_close) at a reference point a few
minutes into the 15-min life (after the illiquid open, before expiry
convergence). Implied NO price = 100 - yes_close. We bucket markets by that
implied NO price and compare to the realized NO-rate.
  gap = realized NO% - implied NO price:
    gap > 0  => the MARKET underprices NO -> a real, market-wide favorite-longshot
                premium a SIMPLE rule (no model) can harvest.
    gap ~ 0  => market is efficient; our +12c gross was model SELECTION skill, not
                a market bias, and a simple rule won't reproduce it.

Reads candle parquets (needs pandas). Run in the container:
  docker compose exec -T v12-engine python scripts/eval_calibration_unconditional.py
"""
import glob
import sqlite3
import pandas as pd
from collections import defaultdict

CANDLES = "/app/data/kalshi/candles"
DB = "/app/data/paper_trade.sqlite"
REF_MIN = 5   # reference candle: ~5 minutes after the market's first candle

con = sqlite3.connect(DB)
settle = {r[0]: r[1] for r in con.execute("select market_ticker, yes_won from settlements")}

buckets = defaultdict(lambda: [0, 0, 0.0])   # decile -> [n_markets, no_wins, sum_no_price]
n_used = 0
n_skip = 0
for f in sorted(glob.glob(CANDLES + "/**/*.parquet", recursive=True)):
    try:
        df = pd.read_parquet(f, columns=["market_ticker", "end_period_ts", "yes_close"])
    except Exception:
        n_skip += 1
        continue
    if df.empty:
        n_skip += 1
        continue
    tk = df["market_ticker"].iloc[0]
    yw = settle.get(tk)
    if yw is None:
        n_skip += 1
        continue
    df = df.sort_values("end_period_ts").reset_index(drop=True)
    ref = df["yes_close"].iloc[min(REF_MIN, len(df) - 1)]
    try:
        yes_px = float(ref)
    except Exception:
        n_skip += 1
        continue
    no_price = 100.0 - yes_px
    if no_price <= 0 or no_price >= 100:
        n_skip += 1
        continue
    no_won = 1 if yw == 0 else 0
    rec = buckets[min(int(no_price // 10), 9)]
    rec[0] += 1
    rec[1] += no_won
    rec[2] += no_price
    n_used += 1

print(f"== UNCONDITIONAL NO calibration (all cached markets, yes_close @ ~min {REF_MIN}) ==")
print("markets used:", n_used, "| skipped:", n_skip)
print(f"{'NO price bkt':>12} | {'mkts':>5} | {'avg NO px':>9} | {'NO win%':>8} | {'gap':>8}")
print("-" * 58)
tot_n = tot_w = 0
tot_p = 0.0
for b in range(10):
    rec = buckets.get(b)
    if not rec or rec[0] == 0:
        continue
    n, w, sp = rec
    avg = sp / n
    wr = 100.0 * w / n
    tot_n += n
    tot_w += w
    tot_p += sp
    print(f"{b*10:>3}-{b*10+9:<3}    | {n:>5} | {avg:>8.1f} | {wr:>7.1f}% | {wr-avg:>+7.1f}")
if tot_n:
    print(f"{'OVERALL':>12} | {tot_n:>5} | {tot_p/tot_n:>8.1f} | {100.0*tot_w/tot_n:>7.1f}% | {100.0*tot_w/tot_n - tot_p/tot_n:>+7.1f}")
print("\ngap > 0 across buckets = market-wide NO underpricing (a SIMPLE rule can harvest).")
print("gap ~ 0 = efficient market; the +12c edge was model selection, not a market premium.")
