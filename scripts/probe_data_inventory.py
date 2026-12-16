#!/usr/bin/env python3
"""Data probe: dump real schemas + coverage of every harness input.
Run from repo root: python3 scripts/probe_data_inventory.py"""
import glob, sqlite3
import pandas as pd

print("=" * 60)
print("1) KALSHI CANDLES (A_candles_backup)")
days = sorted(glob.glob("data/A_candles_backup/*/"))
print(f"   day folders: {len(days)}   first: {days[0]}   last: {days[-1]}")
files = sorted(glob.glob("data/A_candles_backup/*/*.parquet"))
print(f"   total parquets: {len(files)}")
df = pd.read_parquet(files[-1])
print(f"   sample file: {files[-1]}")
print(f"   shape: {df.shape}   columns: {list(df.columns)}")
print(f"   dtypes:\n{df.dtypes.to_string()}")
print(df.head(3).to_string())
tcol = [c for c in df.columns if "ts" in c.lower() or "time" in c.lower()]
if tcol:
    ts = pd.to_datetime(df[tcol[0]])
    print(f"   median row gap: {ts.diff().median()}   span: {ts.min()} -> {ts.max()}")

print("=" * 60)
print("2) COINBASE TICKS (canonical store)")
tf = sorted(glob.glob("data/coinbase/BTC-USD/*/*.parquet"))
df = pd.read_parquet(tf[len(tf) // 2])
print(f"   sample: {tf[len(tf)//2]}   shape: {df.shape}   columns: {list(df.columns)}")
print(df.head(3).to_string())

print("=" * 60)
print("3) SETTLEMENTS (unified)")
con = sqlite3.connect("data/settlements_unified.sqlite")
rows = con.execute("SELECT market_ticker, settled_at, yes_won FROM settlements ORDER BY settled_at LIMIT 3").fetchall()
for r in rows:
    print("  ", r)
print("   per-day settled counts (last 10 days):")
for r in con.execute("SELECT substr(settled_at,1,10) d, COUNT(*) FROM settlements GROUP BY d ORDER BY d DESC LIMIT 10"):
    print("  ", r)

print("=" * 60)
print("4) CANDLE<->SETTLEMENT ticker overlap (join feasibility)")
cand_tickers = set()
for f in files[:: max(1, len(files) // 40)]:
    d = pd.read_parquet(f, columns=None)
    tk = [c for c in d.columns if "ticker" in c.lower()]
    if tk:
        cand_tickers.update(d[tk[0]].unique().tolist())
    else:
        import os
        cand_tickers.add(os.path.basename(f).replace(".parquet", ""))
settle_tickers = {r[0] for r in con.execute("SELECT market_ticker FROM settlements")}
print(f"   candle tickers sampled: {len(cand_tickers)}   settled tickers: {len(settle_tickers)}")
print(f"   overlap in sample: {len(cand_tickers & settle_tickers)}")
print(f"   candle ticker examples: {sorted(cand_tickers)[:3]}")
print(f"   settle ticker examples: {sorted(settle_tickers)[:3]}")

print("=" * 60)
print("5) V12 PIPELINE ENTRYPOINTS (for harness reuse)")
import re
src = open("src/strategies/v12_model.py").read()
for pat in [r"def load_model.*", r"def predict.*", r"def .*features.*", r"class \w+.*"]:
    hits = re.findall(pat, src)
    print(f"   {pat}: {hits[:6]}")
