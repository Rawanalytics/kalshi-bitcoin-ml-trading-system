#!/usr/bin/env python3
"""Favorite-gate edge BY SESSION - should we enable Asia on live B?

B trades `--sessions us,eu` (no Asia). The favorite-gate was validated in
AGGREGATE on A but never broken down per session. Before adding Asia (0-6 UTC)
to live B, check whether the GATED bets (NO-longshot + YES-favorite - exactly
what B would trade under the gate) actually have edge in EACH session on A's
paper fills. Net c/ct, market-level bootstrap CI.

Run on A:  python3 scripts/favorite_gate_by_session.py [db_path]
"""
import sqlite3
import sys
import random

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
con = sqlite3.connect(DB)
settle = {r[0]: r[1] for r in con.execute("select market_ticker, yes_won from settlements")}


def session_of(ts):
    try:
        h = int(ts[11:13])
    except Exception:
        return None
    if 0 <= h < 7:
        return "asia"
    if 7 <= h < 14:
        return "eu"
    return "us"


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
        m = mk[tk] = {"side": s, "ctr": 0, "cost": 0.0, "fee": 0.0,
                      "yw": yw, "sess": session_of(ts)}
    m["ctr"] += c
    m["cost"] += (pc or 0) * c
    m["fee"] += (fc or 0)

# A GATED bet = NO-longshot (NO, fill<50c) OR YES-favorite (YES, fill>50c):
# exactly the markets where market favors YES, which is what live B trades.
gated = {"asia": [], "eu": [], "us": []}
allg = []
for m in mk.values():
    if m["ctr"] <= 0 or m["sess"] is None:
        continue
    avgp = m["cost"] / m["ctr"]
    is_fav = avgp > 50.0
    keep = (m["side"] == "no" and not is_fav) or (m["side"] == "yes" and is_fav)
    if not keep:
        continue
    won = (m["side"] == "no" and m["yw"] == 0) or (m["side"] == "yes" and m["yw"] == 1)
    payoff = 100 * m["ctr"] if won else 0
    net = (payoff - m["cost"] - m["fee"]) / m["ctr"]
    gated[m["sess"]].append(net)
    allg.append(net)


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


print(f"== Favorite-gate edge BY SESSION (only the bets the gate keeps) - {DB} ==")
print("gated bet = NO-longshot OR YES-favorite = what live B trades under the gate\n")
print(f"{'session':<8}{'n':>6}{'net c/ct':>11}{'95% CI':>20}")
print("-" * 45)
for sess in ("asia", "eu", "us"):
    n, mean, ci = stat(gated[sess])
    if n:
        print(f"{sess:<8}{n:>6}{mean:>+10.2f}{f'[{ci[0]:+.1f},{ci[1]:+.1f}]':>20}")
    else:
        print(f"{sess:<8}{0:>6}{'(none)':>11}")
n, mean, ci = stat(allg)
print("-" * 45)
print(f"{'ALL':<8}{n:>6}{mean:>+10.2f}{f'[{ci[0]:+.1f},{ci[1]:+.1f}]':>20}")
print("\nASIA net >0 with CI clear of 0  -> gate has edge in Asia -> safe to add asia to B.")
print("      ASIA CI straddles / below 0      -> keep B on us,eu (do NOT add asia on real money).")
