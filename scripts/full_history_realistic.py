#!/usr/bin/env python3
"""Re-prices engine A's whole paper history at the real ask, with a bootstrap
interval per market, to see whether the edge survives.

Inputs (backups on the laptop):
  data/A_paper_trade.sqlite - A's fills and settlements (about 2,000 markets)
  data/A_v12_predictions.sqlite - recorded yes_bid/yes_ask (the overlapping markets)

Method:
  1. Paper net per market: the settlement against A's recorded fill price.
  2. On the overlapping markets, measure how much better A's fill price is than
     the real ask (the gap in cents per contract, by side; negative means A's
     fill was too good).
  3. Realistic net: charge the real ask (the paper cost minus gap * contracts).
  4. Bootstrap interval on the realistic total, and by price bucket and side.

Known limits (see docs/simulator_audit.md, part 2):
  - A market is booked as a whole on the side of its first fill. In markets
    with fills on both sides this gives the wrong payoff and the wrong gap.
    The script prints how many such markets there are, and the paper total
    with every fill booked on its own side.
  - The gap is measured only on the markets of the prediction log, with one
    logged quote per market. On the YES side that is a handful of markets.
  scripts/harness.py has neither limit: it prices every fill on its own side
  with the quote of its own minute.

Run on laptop:  python3 scripts/full_history_realistic.py
"""
import sqlite3
import sys
import random

FILLS_DB = sys.argv[1] if len(sys.argv) > 1 else "data/A_paper_trade.sqlite"
PRED_DB = sys.argv[2] if len(sys.argv) > 2 else "data/A_v12_predictions.sqlite"

settle = {r[0]: r[1] for r in
          sqlite3.connect(FILLS_DB).execute("select market_ticker, yes_won from settlements")}

mk = {}
by_side = {}  # (ticker, side) -> contracts and cost, every fill on its own side (used for the NOTE only)
for tk, side, c, pc in sqlite3.connect(FILLS_DB).execute(
        "select market_ticker, side, contracts, price_cents from fills"):
    s = (side or "").lower()
    if s not in ("no", "yes"):
        continue
    c = c or 0
    m = mk.setdefault(tk, {"side": s, "ctr": 0, "cost": 0.0})
    m["ctr"] += c
    m["cost"] += (pc or 0) * c
    b = by_side.setdefault((tk, s), {"ctr": 0, "cost": 0.0})
    b["ctr"] += c
    b["cost"] += (pc or 0) * c

pred = {}
try:
    for tk, ya, yb, side in sqlite3.connect(PRED_DB).execute(
            "select market_ticker, yes_ask, yes_bid, side from shadow_signals"):
        if ya and yb and ya >= yb and ya <= 100:
            pred[tk] = (ya, yb)
except Exception as e:
    print("WARN: prediction-log read failed:", e)

dn, dy = [], []
for tk, m in mk.items():
    if tk not in pred or m["ctr"] <= 0:
        continue
    ya, yb = pred[tk]
    avgfill = m["cost"] / m["ctr"]
    ask = ya if m["side"] == "yes" else (100.0 - yb)
    (dy if m["side"] == "yes" else dn).append(avgfill - ask)
d_no = sum(dn) / len(dn) if dn else 0.0
d_yes = sum(dy) / len(dy) if dy else 0.0

rows = []  # (side, avg_fill, paper_net$, realistic_net$)
for tk, m in mk.items():
    yw = settle.get(tk)
    if yw is None or m["ctr"] <= 0:
        continue
    avgfill = m["cost"] / m["ctr"]
    won = (m["side"] == "no" and yw == 0) or (m["side"] == "yes" and yw == 1)
    payoff = 100.0 * m["ctr"] if won else 0.0
    paper = (payoff - m["cost"]) / 100.0
    delta = d_no if m["side"] == "no" else d_yes
    realistic = (payoff - (m["cost"] - delta * m["ctr"])) / 100.0
    rows.append((m["side"], avgfill, paper, realistic))


def stat(xs):
    n = len(xs)
    if n == 0:
        return 0, 0.0, (0.0, 0.0)
    mean = sum(xs) / n
    random.seed(0)
    bs = sorted(sum(random.choice(xs) for _ in range(n)) / n for _ in range(2000))
    return n, mean, (bs[50], bs[1949])


print(f"== Full-history realistic backtest - {len(rows)} settled markets ==")
print(f"Fill optimism (A fill - real ask): NO {d_no:+.2f}c/ct, YES {d_yes:+.2f}c/ct  "
      f"(neg = A filled better than the ask)\n")
pp = [r[2] for r in rows]
rr = [r[3] for r in rows]
_, mp, _ = stat(pp)
_, mr, cir = stat(rr)
print(f"PAPER     total ${sum(pp):+9.2f}   (${mp:+.3f}/mkt)")
print(f"REALISTIC total ${sum(rr):+9.2f}   (${mr:+.3f}/mkt, 95% CI [{cir[0]:+.3f}, {cir[1]:+.3f}])\n")
settled = {tk for tk, m in mk.items() if settle.get(tk) is not None and m["ctr"] > 0}
two_sided = sum(1 for tk in settled if (tk, "no") in by_side and (tk, "yes") in by_side)
paper_by_side = 0.0
for (tk, s), b in by_side.items():
    if tk in settled and b["ctr"] > 0:
        won = (s == "no" and settle[tk] == 0) or (s == "yes" and settle[tk] == 1)
        paper_by_side += ((100.0 * b["ctr"] if won else 0.0) - b["cost"]) / 100.0
print(f"NOTE: {two_sided} of the {len(rows)} markets have fills on both sides, and each is booked above on the side")
print(f"      of its first fill. With every fill on its own side the PAPER total is ${paper_by_side:+.2f}.")
print(f"      The gaps above are measured on {len(dn)} markets (NO) and {len(dy)} markets (YES).\n")
print("REALISTIC $/mkt by entry-price bucket:")
for label, lo, hi in [("extreme<15c", 0, 15), ("low 15-35c", 15, 35),
                      ("mid 35-50c", 35, 50), ("fav >=50c", 50, 101)]:
    sub = [r[3] for r in rows if lo <= r[1] < hi]
    n2, m2, ci2 = stat(sub)
    if n2:
        print(f"  {label:<12} n={n2:<4} ${m2:+.3f}/mkt  CI[{ci2[0]:+.3f},{ci2[1]:+.3f}]  total ${sum(sub):+8.1f}")
print("REALISTIC by side:")
for s in ("no", "yes"):
    sub = [r[3] for r in rows if r[0] == s]
    n2, m2, ci2 = stat(sub)
    if n2:
        print(f"  {s.upper():<4} n={n2:<4} ${m2:+.3f}/mkt  CI[{ci2[0]:+.3f},{ci2[1]:+.3f}]  total ${sum(sub):+8.1f}")
print("\nThe REALISTIC total + CI is the verdict. CI clear of 0 = a real edge that")
print("survives paying the ask. Watch the extreme<15c bucket separately (floor candidate).")
