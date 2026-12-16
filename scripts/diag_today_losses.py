#!/usr/bin/env python3
"""Loss autopsy: per-market realized P&L since a cutoff, biggest losers first,
broken down by ENTRY PRICE bucket and side. Pinpoints whether the damage is the
extreme-longshot tail (model overconfident where NO is priced 1-15c) or
something broader.

Run on B (live) and A (paper):
    python3 scripts/diag_today_losses.py [db_path] [since_iso]
Default since = 2026-06-20T07:37 (when the cap fix let B actually fill).
"""
import sqlite3
import sys

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
SINCE = sys.argv[2] if len(sys.argv) > 2 else "2026-06-20T07:37:00"

con = sqlite3.connect(DB)
settle = {r[0]: r[1] for r in con.execute("select market_ticker, yes_won from settlements")}

mk = {}
for ts, tk, side, c, pc, fc in con.execute(
        "select ts, market_ticker, side, contracts, price_cents, fee_cents "
        "from fills where ts > ? order by ts", (SINCE,)):
    s = (side or "").lower()
    if s not in ("no", "yes"):
        continue
    c = c or 0
    m = mk.setdefault(tk, {"side": s, "ctr": 0, "cost": 0.0, "fee": 0.0,
                           "yw": settle.get(tk), "ts": ts})
    m["ctr"] += c
    m["cost"] += (pc or 0) * c
    m["fee"] += (fc or 0)

settled, open_ = [], []
for tk, m in mk.items():
    if m["ctr"] <= 0:
        continue
    avgp = m["cost"] / m["ctr"]
    if m["yw"] is None:
        open_.append((m["ts"][:16], tk, m["side"], m["ctr"], avgp))
        continue
    won = (m["side"] == "no" and m["yw"] == 0) or (m["side"] == "yes" and m["yw"] == 1)
    payoff = 100 * m["ctr"] if won else 0
    net = (payoff - m["cost"] - m["fee"]) / 100.0  # dollars
    settled.append([m["ts"][:16], tk, m["side"], m["ctr"], avgp,
                    "WON" if won else "LOST", net])

settled.sort(key=lambda r: r[6])  # losers first
total = sum(r[6] for r in settled)

print(f"== Loss autopsy - {DB} - since {SINCE} ==")
print(f"{len(settled)} settled markets, {len(open_)} still open.  "
      f"TOTAL settled P&L: ${total:+.2f}\n")

print(f"worst {min(30, len(settled))} markets (losers first):")
print(f"{'time':<17}{'side':>4}{'ctr':>6}{'entryc':>8}{'result':>7}{'net$':>9}  ticker")
print("-" * 78)
for r in settled[:30]:
    print(f"{r[0]:<17}{r[2]:>4}{r[3]:>6}{r[4]:>8.1f}{r[5]:>7}{r[6]:>+9.2f}  {r[1]}")

print("\n== net by ENTRY-PRICE bucket (the bet side's avg fill c) ==")
for label, lo, hi in [("EXTREME  1-15c", 1, 15), ("low     15-35c", 15, 35),
                      ("mid     35-50c", 35, 50), ("favorite >=50c", 50, 101)]:
    sub = [r[6] for r in settled if lo <= r[4] < hi]
    wins = sum(1 for r in settled if lo <= r[4] < hi and r[5] == "WON")
    if sub:
        print(f"  {label:<15} n={len(sub):<3} win%={100*wins/len(sub):>3.0f}  "
              f"net=${sum(sub):+8.2f}  avg=${sum(sub)/len(sub):+.2f}/mkt")

print("\n== net by SIDE ==")
for s in ("no", "yes"):
    sub = [r[6] for r in settled if r[2] == s]
    if sub:
        print(f"  {s.upper():<4} n={len(sub):<3} net=${sum(sub):+8.2f}")

if open_:
    print(f"\n== {len(open_)} OPEN (unsettled) - not in P&L above ==")
    for r in open_:
        print(f"  {r[0]}  {r[2].upper()} {r[3]} @ {r[4]:.1f}c  {r[1]}")
