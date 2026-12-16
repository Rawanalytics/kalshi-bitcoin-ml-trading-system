#!/usr/bin/env python3
"""Favorite-longshot / market-calibration test: does Kalshi systematically
misprice these 15-min BTC binaries, and WHERE? (The Ilmanen 'is there a durable
premium' question, independent of the v12 model.)

For every settled fill, the entry price (cents) IS the market-implied probability
that THAT side pays off (a NO contract bought at 60c => market implies ~60% NO).
We bucket fills by that implied price and compare to the REALIZED win-rate of the
side. gap = win-rate - price:
   gap > 0  => that side wins MORE than its price -> UNDERPRICED (harvestable)
   gap < 0  => OVERPRICED (you're paying too much)
Favorite-longshot bias = positive gaps at HIGH prices (favorites underpriced),
negative gaps at LOW prices (longshots overpriced).

If NO shows a consistent positive gap, that's the structural premium worth
harvesting (likely with a SIMPLER rule than the overfit model). If gaps are ~0,
there is no durable mispricing and the strategy should be shelved.

NOTE: gap is GROSS; Kalshi fees (~2-3c/contract) must be beaten by the gap for
net profit. Run on A:  python3 scripts/eval_calibration.py
"""
import sqlite3
import sys
from collections import defaultdict

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
SINCE = sys.argv[2] if len(sys.argv) > 2 else "2026-05-21T00:00:00Z"

con = sqlite3.connect(DB)
settle = {r[0]: r[1] for r in con.execute("select market_ticker, yes_won from settlements")}

buckets = defaultdict(lambda: [0, 0, 0.0])   # (side, decile) -> [n, wins, sum_price]
for tk, side, price_c in con.execute(
        "select market_ticker, side, price_cents from fills where ts >= ?", (SINCE,)):
    yw = settle.get(tk)
    if yw is None:
        continue
    s = (side or "").lower()
    if s not in ("no", "yes"):
        continue
    p = price_c or 0
    won = (s == "no" and yw == 0) or (s == "yes" and yw == 1)
    b = min(int(p // 10), 9)
    rec = buckets[(s, b)]
    rec[0] += 1
    rec[1] += 1 if won else 0
    rec[2] += p

print("== Market calibration since", SINCE, "(gap = realized win%% - implied price) ==")
for s in ("no", "yes"):
    tot_n = sum(buckets[(s, b)][0] for b in range(10))
    tot_w = sum(buckets[(s, b)][1] for b in range(10))
    tot_p = sum(buckets[(s, b)][2] for b in range(10))
    print(f"\n-- {s.upper()} side (n={tot_n}) --")
    print(f"{'price bkt':>10} | {'n':>5} | {'avg price':>9} | {'win-rate':>9} | {'gap':>8}")
    print("-" * 58)
    for b in range(10):
        rec = buckets.get((s, b))
        if not rec or rec[0] == 0:
            continue
        n, wins, sp = rec
        avg_price = sp / n
        wr = 100.0 * wins / n
        print(f"{b*10:>3}-{b*10+9:<3}   | {n:>5} | {avg_price:>8.1f} | {wr:>8.1f}% | {wr-avg_price:>+7.1f}")
    if tot_n:
        print(f"{'OVERALL':>10} | {tot_n:>5} | {tot_p/tot_n:>8.1f} | {100.0*tot_w/tot_n:>8.1f}% | {100.0*tot_w/tot_n - tot_p/tot_n:>+7.1f}")
print("\nA consistent POSITIVE gap on NO (esp. that beats ~2-3c fees) = a real,")
print("harvestable favorite-longshot premium. Gaps ~0 = no durable edge -> shelve.")
