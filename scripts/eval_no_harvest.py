#!/usr/bin/env python3
"""Clean NO-harvest backtest: does FLAT-sized, NO-only harvesting of the
confirmed favorite-longshot premium net out positive OUT-OF-SAMPLE?

Calibration showed NO underpriced ~+12c GROSS. The naive strategy leaked it via
fees, OVERSIZING losers (per-market dollar edge << per-fill), and betting the
fair YES side. This isolates the harvest: NO-only, FLAT sizing (each fill = equal
weight = 1 contract), NET of fees, market-level bootstrap CI, across windows.

NET per contract = payoff - price - fee (canonical). 'FLAT permkt' is the
harvest; 'actual permkt' is the leaky contract-weighted (Kelly) sizing, shown for
contrast. Run on A:  python3 scripts/eval_no_harvest.py
"""
import sqlite3
import sys
import random
from datetime import datetime, timezone
from collections import defaultdict

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
TRADED_HOURS = {1, 3, 4, 6, 8, 12, 13, 14, 16, 17, 18, 21, 22, 23}
CUT = "2026-06-09T16:49:17Z"      # 1f cutover
FWD = "2026-06-14T04:00:00Z"      # forward (post-halt) start
FAR = "2099-01-01T00:00:00Z"
WINDOWS = [
    ("full (05-21->now)", "2026-05-21T00:00:00Z", FAR),
    ("held-out (pre-1f)", "2026-05-21T00:00:00Z", CUT),
    ("forward only",      FWD,                    FAR),
]

con = sqlite3.connect(DB)
settle = {r[0]: r[1] for r in con.execute("select market_ticker, yes_won from settlements")}


def load(since, end):
    out = []
    for ts, tk, side, contracts, price_c, fee_c in con.execute(
            "select ts, market_ticker, side, contracts, price_cents, fee_cents "
            "from fills where ts>=? and ts<?", (since, end)):
        yw = settle.get(tk)
        if yw is None:
            continue
        try:
            hr = datetime.fromisoformat(ts).astimezone(timezone.utc).hour
        except Exception:
            continue
        if hr not in TRADED_HOURS:
            continue
        if (side or "").lower() != "no":
            continue
        net = (100 if yw == 0 else 0) - (price_c or 0) - (fee_c or 0)
        out.append((tk, net, contracts or 0))
    return out


def stats(fills):
    if not fills:
        return None
    mk = defaultdict(list)
    for tk, net, c in fills:
        mk[tk].append(net)
    pm = [sum(v) / len(v) for v in mk.values()]          # FLAT: equal weight per fill
    mean = sum(pm) / len(pm)
    random.seed(0)
    boot = sorted(sum(random.choice(pm) for _ in range(len(pm))) / len(pm) for _ in range(4000))
    flat_dollars = sum(net for _, net, _ in fills) / 100.0
    mkw = defaultdict(lambda: [0.0, 0])
    for tk, net, c in fills:
        mkw[tk][0] += net * c
        mkw[tk][1] += c
    pmw = [v[0] / v[1] for v in mkw.values() if v[1] > 0]
    meanw = sum(pmw) / len(pmw) if pmw else float("nan")
    return len(pm), len(fills), mean, boot[100], boot[3899], flat_dollars, meanw


print("== NO-only harvest: FLAT sizing vs actual, NET of fees, market-level bootstrap CI ==")
print(f"{'window':>20} | {'mkts':>5} | {'fills':>5} | {'FLAT net c/ct':>12} | {'95% CI':>16} | {'$ @1ct':>8} | {'actual c/ct':>11}")
print("-" * 100)
for label, s, e in WINDOWS:
    r = stats(load(s, e))
    if r is None:
        print(f"{label:>20} | (no NO fills)")
        continue
    nm, nf, mean, lo, hi, fd, meanw = r
    print(f"{label:>20} | {nm:>5} | {nf:>5} | {mean:>+11.2f} | [{lo:>+5.2f},{hi:>+6.2f}] | {fd:>+7.1f} | {meanw:>+10.2f}")
print()
print("FLAT net = NO-only net c/contract with equal sizing (the harvest). actual = contract-")
print("weighted (leaky Kelly). If FLAT net clears the ~2-3c fee bar with CI clear of 0 on the big")
print("'full' sample, the premium is real AND flat-sizing harvests it. If FLAT >> actual, the")
print("oversizing was the main leak.")
