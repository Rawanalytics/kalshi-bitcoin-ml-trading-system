#!/usr/bin/env python3
"""Data probe, part 2: candle<->settlement join, coverage density, book quality.
Run from repo root after build_settlements_unified.py."""
import glob, os, re, sqlite3
from collections import Counter
import pandas as pd

CANDLE_DIRS = ["data/A_candles_backup", "data/B_backup_20260702/kalshi-btc/data/kalshi/candles"]

files = []
for d in CANDLE_DIRS:
    files += glob.glob(f"{d}/*/*.parquet")
tickers = {os.path.basename(f).replace(".parquet", ""): f for f in files}
print(f"candle market files: {len(files)}  unique tickers: {len(tickers)}")

con = sqlite3.connect("file:data/settlements_unified.sqlite?mode=ro", uri=True)
settled = {r[0]: r[1] for r in con.execute("SELECT market_ticker, yes_won FROM settlements")}
joined = sorted(set(tickers) & set(settled))
print(f"settled tickers: {len(settled)}   JOINED (harness universe): {len(joined)}")

by_day = Counter(t[9:16] for t in joined)  # ticker date part e.g. 26JUN13
print(f"joined by day (first/last 6): {sorted(by_day.items())[:6]} ... {sorted(by_day.items())[-6:]}")

print("\n=== book quality across joined markets (sample ~120) ===")
sample = joined[:: max(1, len(joined) // 120)]
rows_tot = empty_book = wide = usable_markets = 0
spreads = []
for t in sample:
    df = pd.read_parquet(tickers[t])
    rows_tot += len(df)
    eb = ((df.yes_bid_close <= 1) & (df.yes_ask_close >= 99)).sum()
    empty_book += eb
    sp = (df.yes_ask_close - df.yes_bid_close)
    spreads += sp[(df.yes_bid_close > 1) | (df.yes_ask_close < 99)].tolist()
    wide += (sp >= 20).sum()
    if len(df) >= 10 and eb < len(df) / 2:
        usable_markets += 1
print(f"sampled markets: {len(sample)}  usable (>=10 rows, <50% empty-book): {usable_markets}")
print(f"minutes total: {rows_tot}  empty-book minutes: {empty_book} ({100*empty_book/max(1,rows_tot):.1f}%)")
if spreads:
    s = pd.Series(spreads)
    print(f"spread (non-empty minutes): median {s.median():.0f}c  p75 {s.quantile(.75):.0f}c  p95 {s.quantile(.95):.0f}c")

print("\n=== v12 pipeline entrypoints ===")
src = open("src/strategies/v12_model.py").read()
for pat in [r"def \w*load\w*\([^)]*\)", r"def \w*predict\w*\([^)]*\)", r"def \w*feature\w*\([^)]*\)", r"def \w*signal\w*\([^)]*\)"]:
    print(f"  {pat}: {re.findall(pat, src)[:5]}")
print("\nfeature modules:", [os.path.basename(p) for p in glob.glob('src/features/*.py')])
print("model artifacts:", [p for p in glob.glob('data/v12_*.pkl')])
