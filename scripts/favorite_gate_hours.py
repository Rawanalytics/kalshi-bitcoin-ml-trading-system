#!/usr/bin/env python3
"""Favorite-gate edge: B's 17 traded hours vs the 7 hours B currently SKIPS.

B's engine trades 17 of 24 UTC hours - {1,3,4,6,8,12,13,14,15,16,17,18,19,20,21,
22,23} - skipping 0,2,5,7,9,10,11. That hour list predates BOTH the "hours are
noise" finding and the favorite-gate. This checks, on A's all-hours paper data,
whether the GATED bets (NO-longshot + YES-favorite) pay in the SKIPPED hours too
- i.e. is going 24/7 justified, or are those hours genuinely bad (thin
liquidity)?

Run on A:  python3 scripts/favorite_gate_hours.py [db_path]
"""
import sqlite3
import sys
import random

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
HRS = {1, 3, 4, 6, 8, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
SKIPPED = [0, 2, 5, 7, 9, 10, 11]
con = sqlite3.connect(DB)
settle = {r[0]: r[1] for r in con.execute("select market_ticker, yes_won from settlements")}

mk = {}
for ts, tk, side, c, pc, fc in con.execute(
        "select ts, market_ticker, side, contracts, price_cents, fee_cents "
        "from fills order by ts"):
    yw = settle.get(tk)
    if yw is None:
        continue
    s = (side or "").lower()
    if s not in ("no", "yes"):
        continue
    c = c or 0
    m = mk.get(tk)
    if m is None:
        try:
            hr = int(ts[11:13])
        except Exception:
            hr = None
        m = mk[tk] = {"side": s, "ctr": 0, "cost": 0.0, "fee": 0.0, "yw": yw, "hr": hr}
    m["ctr"] += c
    m["cost"] += (pc or 0) * c
    m["fee"] += (fc or 0)

inc, exc, per_hr = [], [], {}
for m in mk.values():
    if m["ctr"] <= 0 or m["hr"] is None:
        continue
    avgp = m["cost"] / m["ctr"]
    is_fav = avgp > 50.0
    if not ((m["side"] == "no" and not is_fav) or (m["side"] == "yes" and is_fav)):
        continue
    won = (m["side"] == "no" and m["yw"] == 0) or (m["side"] == "yes" and m["yw"] == 1)
    net = ((100 * m["ctr"] if won else 0) - m["cost"] - m["fee"]) / m["ctr"]
    (inc if m["hr"] in HRS else exc).append(net)
    per_hr.setdefault(m["hr"], []).append(net)


def stat(xs):
    n = len(xs)
    if n == 0:
        return n, float("nan"), (float("nan"), float("nan"))
    mean = sum(xs) / n
    if n >= 2:
        random.seed(0)
        bs = sorted(sum(random.choice(xs) for _ in range(n)) / n for _ in range(2000))
        ci = (bs[50], bs[1949])
    else:
        ci = (float("nan"), float("nan"))
    return n, mean, ci


print(f"== Favorite-gate: B's 17 traded hours vs the 7 SKIPPED hours - {DB} ==\n")
for label, xs in [("B trades (17h)", inc), ("B SKIPS (0,2,5,7,9,10,11)", exc)]:
    n, mean, ci = stat(xs)
    print(f"{label:<28} n={n:<5} net={mean:+.2f}c  CI[{ci[0]:+.1f},{ci[1]:+.1f}]")
print("\nThe 7 skipped hours individually (noisy - few markets each):")
for hr in SKIPPED:
    n, mean, ci = stat(per_hr.get(hr, []))
    if n:
        print(f"  hour {hr:>2} UTC: n={n:<4} net={mean:+.2f}c  CI[{ci[0]:+.1f},{ci[1]:+.1f}]")
    else:
        print(f"  hour {hr:>2} UTC: (no gated bets)")
print("\nIf 'B SKIPS' net >0 with CI clear of 0 -> the gate pays the skipped hours too")
print("  -> 24/7 is justified. If flat/negative or very thin -> keep current hours (likely a")
print("     liquidity reason). Per-hour rows are noisy; weight the grouped 'B SKIPS' line.")
