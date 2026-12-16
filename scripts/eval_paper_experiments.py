#!/usr/bin/env python3
"""Two paper experiments (no money) on widening a thin edge:

  EXP 1 - Fee lever: net edge by WITHIN-MARKET fill rank, plus simulated net$ if
          we keep only the first N fills per market. If rank 2-5 fills are
          net-negative, fewer entries/market cuts the ~5x fee tax and lifts net.

  EXP 2 - YES-cut: market-level NET edge + bootstrap CI for ALL vs NO-only vs
          YES-only. If NO-only clears the bar and ALL doesn't, drop/curb YES.

NET PnL = payoff - price_cents - fee_cents (matches canonical eval). Traded hours
only, since 2026-06-09.
Run on Droplet A:  cd /root/kalshi-btc && python3 scripts/eval_paper_experiments.py
"""
import sqlite3
import sys
import random
from datetime import datetime, timezone
from collections import defaultdict

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
SINCE = sys.argv[2] if len(sys.argv) > 2 else "2026-06-09T16:49:17Z"
END = sys.argv[3] if len(sys.argv) > 3 else "2099-01-01T00:00:00Z"   # optional held-out window end
TRADED_HOURS = {1, 3, 4, 6, 8, 12, 13, 14, 16, 17, 18, 21, 22, 23}

con = sqlite3.connect(DB)
settle = {r[0]: r[1] for r in con.execute("select market_ticker, yes_won from settlements")}

fills = []   # (market, ts, side, contracts, net_pnl_per_contract)
for ts, tk, side, contracts, price_c, fee_c in con.execute(
        "select ts, market_ticker, side, contracts, price_cents, fee_cents from fills where ts >= ? and ts < ?", (SINCE, END)):
    yw = settle.get(tk)
    if yw is None:
        continue
    try:
        hr = datetime.fromisoformat(ts).astimezone(timezone.utc).hour
    except Exception:
        continue
    if hr not in TRADED_HOURS:
        continue
    s = (side or "").lower()
    if s not in ("no", "yes"):
        continue
    payoff = 100 if ((s == "no" and yw == 0) or (s == "yes" and yw == 1)) else 0
    net_pc = payoff - (price_c or 0) - (fee_c or 0)
    fills.append((tk, ts, s, contracts or 0, net_pc))

if not fills:
    print("no settled traded-hour fills found"); sys.exit(0)


def market_level(subset):
    mk = defaultdict(lambda: [0.0, 0])
    sf = 0.0
    n = 0
    for f in subset:
        mk[f[0]][0] += f[4] * f[3]
        mk[f[0]][1] += f[3]
        sf += f[4]
        n += 1
    pm = [v[0] / v[1] for v in mk.values() if v[1] > 0]
    if not pm:
        return None
    mean = sum(pm) / len(pm)
    random.seed(0)
    boot = sorted(sum(random.choice(pm) for _ in range(len(pm))) / len(pm) for _ in range(4000))
    return (len(pm), n, sf / n, mean, boot[100], boot[3899], sum(v[0] for v in mk.values()) / 100.0)


# ---------- EXP 1: within-market fill rank ----------
by_market = defaultdict(list)
for f in fills:
    by_market[f[0]].append(f)
for m in by_market:
    by_market[m].sort(key=lambda x: x[1])

rank = defaultdict(lambda: [0.0, 0, 0])   # rank -> [net_cents, contracts, n_fills]
cap_net = defaultdict(float)              # keep-first-N -> net$
for m, fl in by_market.items():
    for i, f in enumerate(fl):
        r = i + 1 if i < 5 else 6
        rank[r][0] += f[4] * f[3]
        rank[r][1] += f[3]
        rank[r][2] += 1
        for N in range(1, 7):
            if i < N:
                cap_net[N] += f[4] * f[3] / 100.0

full_net = sum(f[4] * f[3] for f in fills) / 100.0

print("== EXP 1: net edge by WITHIN-MARKET fill rank (fee lever) ==")
print(f"{'rank':>6} | {'fills':>6} | {'net c/contract':>14} | {'net $':>9}")
print("-" * 46)
for r in sorted(rank):
    nc, c, nf = rank[r]
    lbl = str(r) if r < 6 else "6+"
    print(f"{lbl:>6} | {nf:>6} | {(nc/c if c else 0):>+13.2f} | {nc/100:>+8.2f}")
print("\n  net $ if we keep only the first N fills per market:")
for N in range(1, 7):
    print(f"    first-{N}: ${cap_net[N]:+.2f}")
print(f"    all fills: ${full_net:+.2f}")

# ---------- EXP 2: ALL vs NO-only vs YES-only ----------
print("\n== EXP 2: market-level NET edge - ALL vs NO-only vs YES-only (YES-cut) ==")
print(f"{'subset':>9} | {'mkts':>5} | {'fills':>6} | {'perfill':>8} | {'permkt':>7} | {'95% CI':>17} | {'net$':>8}")
print("-" * 80)
for label, sub in (("ALL", fills),
                   ("NO-only", [f for f in fills if f[2] == "no"]),
                   ("YES-only", [f for f in fills if f[2] == "yes"])):
    res = market_level(sub)
    if res is None:
        print(f"{label:>9} | (none)"); continue
    nm, n, pf, pm_, lo, hi, nd = res
    print(f"{label:>9} | {nm:>5} | {n:>6} | {pf:>+7.2f} | {pm_:>+6.2f} | [{lo:>+5.2f},{hi:>+6.2f}] | {nd:>+7.2f}")

print("\nRead EXP1: if rank 2-5 net c/contract <= 0, later entries pay fees without")
print("  adding edge -> cap entries/market. Compare first-N net$ vs all-fills net$.")
print("Read EXP2: if NO-only's CI lower bound clears 0 (ideally +5) while ALL's doesn't,")
print("  curbing/dropping YES is the lever. YES-only shows what we'd be cutting.")
