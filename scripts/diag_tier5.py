#!/usr/bin/env python3
"""Diagnose the phantom Tier-5 'daily realized loss'. Reproduces the circuit
breaker's realized_pnl_cents query and dumps the raw inputs, so we can see WHY it
returns a loss (~-$112) that doesn't match the real +$5.55 net. Read-only, stdlib.
Run on B:  python3 scripts/diag_tier5.py
"""
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
STRAT = "v12_model"
con = sqlite3.connect(DB)
con.row_factory = sqlite3.Row

now = datetime.now(timezone.utc)
today_start = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
print("now (UTC)   :", now.isoformat())
print("today_start :", today_start)

cols = [d[0] for d in con.execute("select * from fills limit 1").description]
print("\nfills columns:", cols)

rows = con.execute("select ts, market_ticker, side from fills order by ts").fetchall()
print(f"total fills: {len(rows)}")
if rows:
    print("first fill ts:", repr(rows[0]["ts"]))
    print("last  fill ts:", repr(rows[-1]["ts"]))
today_fills = [r for r in rows if str(r["ts"]) >= today_start]
print(f"fills with ts >= today_start: {len(today_fills)}  (should be ~0 if no trades today)")

srows = con.execute("select yes_won from settlements").fetchall()
print(f"\nsettlements: {len(srows)}")
print("yes_won (value, type) counts:",
      dict(Counter((r["yes_won"], type(r["yes_won"]).__name__) for r in srows)))

base = """
SELECT COALESCE(SUM(
  (CASE WHEN (f.side='yes' AND s.yes_won=1) OR (f.side='no' AND s.yes_won=0)
        THEN 100.0 ELSE 0.0 END - f.price_cents) * f.contracts - f.fee_cents
), 0)
FROM fills f JOIN settlements s ON f.market_ticker = s.market_ticker
WHERE f.strategy = ? {clause}
"""
print("\n== reproduced realized_pnl_cents (the CB's exact query) ==")
for label, clause, params in [
    ("since today_start", "AND f.ts >= ?", [STRAT, today_start]),
    ("all-time",          "",              [STRAT]),
]:
    try:
        v = con.execute(base.format(clause=clause), params).fetchone()[0]
        print(f"  [{label:>18}] {v:>11.0f} cents = ${v/100:+.2f}")
    except Exception as e:
        print(f"  [{label:>18}] query FAILED: {e}")

# does f.strategy actually match 'v12_model'?
print("\nfills.strategy value counts:")
try:
    for r in con.execute("select strategy, count(*) n from fills group by strategy").fetchall():
        print("   ", repr(r["strategy"]), "->", r["n"])
except Exception as e:
    print("   (no strategy column?)", e)

# WON vs lost classification by the SQL win-logic (all-time)
q2 = """
SELECT (CASE WHEN (f.side='yes' AND s.yes_won=1) OR (f.side='no' AND s.yes_won=0)
             THEN 'WON' ELSE 'lost' END) AS r, COUNT(*) n
FROM fills f JOIN settlements s ON f.market_ticker = s.market_ticker
WHERE f.strategy = ? GROUP BY r
"""
print("\nfills classified by the SQL win-logic (all-time):")
try:
    for r in con.execute(q2, [STRAT]).fetchall():
        print(f"   {r['r']}: {r['n']}")
except Exception as e:
    print("   failed:", e)

print("\nIf 'WON' is 0 (but the eval shows wins) -> win-detection (yes_won type")
print("mismatch) is the bug. If 'fills >= today_start' is large -> ts re-stamping.")
print("If f.strategy doesn't match 'v12_model' -> a strategy-name mismatch.")
