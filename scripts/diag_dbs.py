#!/usr/bin/env python3
"""Locate the model's prediction log. Lists every *.sqlite under data/, its
tables, row counts, and columns, flagging any table that stores predictions
(a column matching pred / P_no).
  python3 scripts/diag_dbs.py
"""
import sqlite3
import glob
import os

paths = sorted(set(glob.glob("data/**/*.sqlite", recursive=True)) | set(glob.glob("data/*.sqlite")))
if not paths:
    print("No *.sqlite files found under data/")
for f in paths:
    try:
        sz = os.path.getsize(f)
        c = sqlite3.connect(f)
        tabs = [r[0] for r in c.execute("select name from sqlite_master where type='table'")]
        print(f"\n== {f}  ({sz // 1024} KB) ==")
        if not tabs:
            print("   (no tables)")
        for t in tabs:
            try:
                n = c.execute(f"select count(*) from '{t}'").fetchone()[0]
            except Exception as e:
                n = f"err:{e}"
            cols = [d[1] for d in c.execute(f"PRAGMA table_info('{t}')")]
            flag = "   <-- PREDICTIONS?" if any(("pred" in col.lower() or "p_no" in col.lower()) for col in cols) else ""
            print(f"   {t}: {n} rows{flag}")
            print(f"        cols = {cols}")
        c.close()
    except Exception as e:
        print(f"\n== {f} == ERR {e}")
