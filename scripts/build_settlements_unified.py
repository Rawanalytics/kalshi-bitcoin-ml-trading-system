#!/usr/bin/env python3
"""Build data/settlements_unified.sqlite from all backed-up sources.
Reproducible: safe to re-run anytime; rebuilds from scratch. Run from repo root."""
import os, sqlite3

SOURCES = [  # priority order: first writer wins a ticker
    ("A_final",      "data/A_paper_trade_final.sqlite"),
    ("B_live",       "data/B_backup_20260702/kalshi-btc/data/paper_trade.sqlite"),
    ("B_pre_retest", "data/B_backup_20260702/kalshi-btc/data/paper_trade.PRE_RETEST_20260614_030422.sqlite"),
    ("A_nonfinal",   "data/A_paper_trade.sqlite"),
]
OUT = "data/settlements_unified.sqlite"

if os.path.exists(OUT):
    os.remove(OUT)
u = sqlite3.connect(OUT)
u.execute("CREATE TABLE settlements (market_ticker TEXT PRIMARY KEY, settled_at TEXT, yes_won INTEGER, source TEXT, origin TEXT)")
conflicts = 0
for origin, path in SOURCES:
    if not os.path.exists(path):
        print(f"{origin}: MISSING {path}")
        continue
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT market_ticker, settled_at, yes_won, source FROM settlements").fetchall()
    except sqlite3.OperationalError as e:
        print(f"{origin}: no settlements table ({e})")
        continue
    added = 0
    for tkr, ts, yw, src in rows:
        cur = u.execute("SELECT yes_won FROM settlements WHERE market_ticker=?", (tkr,)).fetchone()
        if cur is None:
            u.execute("INSERT INTO settlements VALUES (?,?,?,?,?)", (tkr, ts, int(yw), src, origin))
            added += 1
        elif int(cur[0]) != int(yw):
            conflicts += 1
            print(f"  CONFLICT {tkr}: kept {cur[0]}, {origin} says {yw}")
    print(f"{origin}: {len(rows)} rows, {added} new")
u.commit()
tot, mn, mx = u.execute("SELECT COUNT(*), MIN(settled_at), MAX(settled_at) FROM settlements").fetchone()
nw = u.execute("SELECT AVG(1 - yes_won) FROM settlements").fetchone()[0]
print(f"\nUNIFIED: {tot} settlements, {str(mn)[:10]} -> {str(mx)[:10]}, conflicts: {conflicts}, NO-win rate: {nw:.3f}")
