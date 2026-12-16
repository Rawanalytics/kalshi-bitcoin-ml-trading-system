#!/usr/bin/env python3
"""Count recent NO fills in a fills DB, by UTC hour, flagging B's trading hours.

For comparing A (all-hours, breakers-off, PAPER canary) vs B (17hr, gated, LIVE)
to sanity-check whether B is firing far less than the SAME model fires on A -
i.e. is B's dry spell a bug, or just the decay (model finding no signals)?

  python3 scripts/recent_fills.py [db_path] [hours_back]
"""
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone, timedelta

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
HB = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
BHOURS = {1, 3, 4, 6, 8, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}

con = sqlite3.connect(DB)
cut = (datetime.now(timezone.utc) - timedelta(hours=HB)).isoformat()
rows = con.execute(
    "select ts, side, market_ticker from fills where ts >= ? order by ts", (cut,)
).fetchall()

no_byhr = Counter()
no_mkts = set()
no_in_bhrs = 0
for ts, side, tk in rows:
    if (side or "").lower() != "no":
        continue
    try:
        h = datetime.fromisoformat(ts).astimezone(timezone.utc).hour
    except Exception:
        continue
    no_byhr[h] += 1
    no_mkts.add(tk)
    if h in BHOURS:
        no_in_bhrs += 1

n_no = sum(no_byhr.values())
print(f"== {DB} - last {HB:.0f}h ==")
print(f"  total fills: {len(rows)}  |  NO fills: {n_no}  across {len(no_mkts)} markets")
print(f"  NO fills in B's 17 trading hours: {no_in_bhrs}   <-- the apples-to-apples number")
if no_byhr:
    print("  NO fills by UTC hour: " + ", ".join(f"{h}:{no_byhr[h]}" for h in sorted(no_byhr)))
last = con.execute("select max(ts) from fills").fetchone()[0]
print(f"  most-recent fill of ANY kind: {last}")
