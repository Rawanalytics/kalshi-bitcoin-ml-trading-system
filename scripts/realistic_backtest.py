#!/usr/bin/env python3
"""Realistic (spread-charged) edge test - does the model's edge survive paying
the ACTUAL ask instead of the midpoint?

Reads the always-on prediction log (yes_bid/yes_ask + would_signal + side per
market) joined to settlements, and computes net per contract two ways:
  PAPER (mid): buy at the bid/ask midpoint (what the paper sim ~assumes)
  LIVE  (ask): buy at the real ask you'd cross (what B actually pays)

If LIVE flips negative where PAPER is positive, the edge is a fill-model
artifact and the strategy needs tight-spread gating - or doesn't work live.

Run on A:  python3 scripts/realistic_backtest.py [pred_db] [settle_db]
"""
import sqlite3
import sys

PRED = sys.argv[1] if len(sys.argv) > 1 else "data/v12_predictions.sqlite"
SETTLE_DB = sys.argv[2] if len(sys.argv) > 2 else "data/paper_trade.sqlite"

settle = {r[0]: r[1] for r in
          sqlite3.connect(SETTLE_DB).execute("select market_ticker, yes_won from settlements")}
con = sqlite3.connect(PRED)

rows = []  # (side, live_fill_cents, live_net, mid_net, won)
for tk, ya, yb, side, ws in con.execute(
        "select market_ticker, yes_ask, yes_bid, side, would_signal from shadow_signals"):
    if not ws or side not in ("no", "yes"):
        continue
    yw = settle.get(tk)
    if yw is None or ya is None or yb is None:
        continue
    if ya <= 0 or yb <= 0 or ya < yb or ya > 100:
        continue
    mid = (ya + yb) / 2.0
    if side == "yes":
        live_fill, mid_fill = ya, mid
    else:  # no: NO ask = 100 - yes_bid
        live_fill, mid_fill = 100.0 - yb, 100.0 - mid
    won = (side == "no" and yw == 0) or (side == "yes" and yw == 1)
    payoff = 100.0 if won else 0.0
    rows.append((side, live_fill, payoff - live_fill, payoff - mid_fill, won))

n = len(rows)
print(f"== Realistic vs paper edge - {PRED} - {n} signaled+settled markets ==\n")
if n == 0:
    print("No usable rows (need would_signal=1 markets w/ bid/ask + settlement).")
    print("If the prediction logger is young, there may not be much data yet.")
    sys.exit()


def agg(sub, label):
    if not sub:
        return
    k = len(sub)
    live = sum(r[2] for r in sub) / k
    mid = sum(r[3] for r in sub) / k
    wr = 100 * sum(1 for r in sub if r[4]) / k
    print(f"  {label:<15} n={k:<4} win%={wr:>3.0f}  "
          f"PAPER(mid)={mid:+6.1f}c/ct  LIVE(ask)={live:+6.1f}c/ct  spread-cost={mid - live:+5.1f}c")


print("per-contract c, GROSS of fees (fees make LIVE worse still)")
print("-" * 78)
agg(rows, "ALL")
print("--- by entry price (live ask) ---")
for label, lo, hi in [("extreme 1-15c", 1, 15), ("low 15-35c", 15, 35),
                      ("mid 35-50c", 35, 50), ("fav >=50c", 50, 101)]:
    agg([r for r in rows if lo <= r[1] < hi], label)
print("--- by side ---")
for s in ("no", "yes"):
    agg([r for r in rows if r[0] == s], s.upper())

print("\nLIVE(ask) is the realistic edge. Negative where PAPER(mid) is positive =")
print("the spread is eating the edge. (Uses first-eval bid/ask per market - an approximation.)")
