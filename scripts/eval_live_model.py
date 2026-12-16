#!/usr/bin/env python3
"""Evaluate the LIVE model's OWN fills (Droplet B): per-market breakdown + summary
(markets traded, fills, win-rate, net $ P&L, per-contract edge).

This reads only the engine's fills table, so trades I placed by hand on Kalshi
are not included. To drop a market anyway, add its ticker to EXCLUDE below.

NET per market = payoff - cost - fees, in real dollars. Run on B:
  python3 scripts/eval_live_model.py [db_path]
"""
import sqlite3
import sys
from collections import defaultdict

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
SINCE = sys.argv[2] if len(sys.argv) > 2 else None  # optional ISO ts; only fills at/after this (cohort)
EXCLUDE = set()   # e.g. {"KXBTC15M-26JUN161430-30"} to drop a market from the eval

con = sqlite3.connect(DB)
settle = {r[0]: r[1] for r in con.execute("select market_ticker, yes_won from settlements")}

mk = defaultdict(lambda: {"ctr": 0, "cost": 0, "fee": 0, "n": 0, "side": "", "ts": ""})
_q = "select ts, market_ticker, side, contracts, price_cents, fee_cents from fills"
_params = []
if SINCE:
    _q += " where ts >= ?"
    _params.append(SINCE)
_q += " order by ts"
for ts, tk, side, c, pc, fc in con.execute(_q, _params):
    if tk in EXCLUDE:
        continue
    m = mk[tk]
    c = c or 0
    m["ctr"] += c
    m["cost"] += (pc or 0) * c
    m["fee"] += (fc or 0)
    m["n"] += 1
    m["side"] = side or m["side"]
    if not m["ts"]:
        m["ts"] = ts or ""

print(f"== LIVE MODEL eval - DB={DB}" + (f" - cohort SINCE {SINCE}" if SINCE else " - all-time") + " ==")
if EXCLUDE:
    print("EXCLUDED tickers:", ", ".join(sorted(EXCLUDE)))
print(f"{'market_ticker':40}{'side':5}{'fills':>6}{'ctr':>5}{'avgc':>6}{'result':>9}{'net$':>8}")
print("-" * 80)

tot = 0.0
tctr = 0
nm = nset = nwin = nf = pend = 0
for tk, m in sorted(mk.items(), key=lambda x: x[1]["ts"]):
    yw = settle.get(tk)
    ctr = m["ctr"]
    avg = m["cost"] / ctr if ctr else 0
    nm += 1
    nf += m["n"]
    if yw is None:
        print(f"{tk:40}{m['side']:5}{m['n']:>6}{ctr:>5}{avg:>6.0f}{'PENDING':>9}{'-':>8}")
        pend += 1
        continue
    won = (m["side"] == "no" and yw == 0) or (m["side"] == "yes" and yw == 1)
    net = ((100 * ctr if won else 0) - m["cost"] - m["fee"]) / 100.0
    tot += net
    tctr += ctr
    nset += 1
    nwin += 1 if won else 0
    print(f"{tk:40}{m['side']:5}{m['n']:>6}{ctr:>5}{avg:>6.0f}{('WON' if won else 'lost'):>9}{net:>+8.2f}")

print("-" * 80)
print(f"markets traded: {nm}  (settled {nset}, pending {pend}) | fills: {nf} | contracts: {tctr}")
if nset:
    print(f"win-rate: {100 * nwin / nset:.0f}%  ({nwin}/{nset} settled)")
    line = f"NET P&L (settled): ${tot:+.2f}"
    if tctr:
        line += f"  |  per-contract: {100 * tot / tctr:+.2f}c"
    print(line)
print("\nReads ONLY the engine's own fills - manual Kalshi trades are not here.")
print("Tiny sample so far -> treat as noise, not verdict. To drop a market, add its")
print("ticker to EXCLUDE at the top and re-run.")
