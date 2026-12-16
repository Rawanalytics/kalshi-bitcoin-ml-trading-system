#!/usr/bin/env python3
"""NO-only realistic edge by fine NO-price bins - to pick the trading band.
Charges the real ask (delta-adjusted from the prediction-log overlap).
Run on laptop: python3 scripts/no_only_range.py
"""
import sqlite3
import random

FILLS = "data/A_paper_trade.sqlite"
PRED = "data/A_v12_predictions.sqlite"

settle = {r[0]: r[1] for r in sqlite3.connect(FILLS).execute(
    "select market_ticker, yes_won from settlements")}
mk = {}
for tk, side, c, pc in sqlite3.connect(FILLS).execute(
        "select market_ticker, side, contracts, price_cents from fills"):
    if (side or "").lower() != "no":
        continue
    c = c or 0
    m = mk.setdefault(tk, {"ctr": 0, "cost": 0.0})
    m["ctr"] += c
    m["cost"] += (pc or 0) * c

pred = {}
for tk, ya, yb in sqlite3.connect(PRED).execute(
        "select market_ticker, yes_ask, yes_bid from shadow_signals"):
    if ya and yb and ya >= yb and ya <= 100:
        pred[tk] = (ya, yb)

dn = [m["cost"] / m["ctr"] - (100 - pred[tk][1])
      for tk, m in mk.items() if tk in pred and m["ctr"] > 0]
delta = sum(dn) / len(dn) if dn else 0.0

rows = []
for tk, m in mk.items():
    yw = settle.get(tk)
    if yw is None or m["ctr"] <= 0:
        continue
    avgfill = m["cost"] / m["ctr"]
    payoff = 100.0 * m["ctr"] if yw == 0 else 0.0  # NO wins when yes_won==0
    realistic = (payoff - (m["cost"] - delta * m["ctr"])) / 100.0
    rows.append((avgfill, realistic, yw == 0))


def stat(xs):
    n = len(xs)
    if n == 0:
        return 0, 0.0, (0.0, 0.0)
    mean = sum(xs) / n
    random.seed(0)
    bs = sorted(sum(random.choice(xs) for _ in range(n)) / n for _ in range(2000))
    return n, mean, (bs[50], bs[1949])


print(f"NO-only realistic edge by NO fill price (delta={delta:+.2f}c/ct charged):\n")
print(f"{'NO price':<12}{'n':>5}{'win%':>6}{'$/mkt':>9}{'95% CI':>20}{'cum$':>9}")
cum = 0.0
for lo, hi in [(0, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 50), (50, 101)]:
    sub = [r[1] for r in rows if lo <= r[0] < hi]
    wins = sum(1 for r in rows if lo <= r[0] < hi and r[2])
    n, m, ci = stat(sub)
    if n:
        tot = sum(sub)
        cum += tot
        print(f"{f'{lo}-{hi}c':<12}{n:>5}{100*wins/n:>5.0f}%{m:>+9.2f}"
              f"{f'[{ci[0]:+.1f},{ci[1]:+.1f}]':>20}{tot:>+9.0f}")
