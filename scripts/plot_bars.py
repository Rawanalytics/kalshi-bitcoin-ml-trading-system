#!/usr/bin/env python3
"""BTC dollar bars vs time bars - candlesticks, side by side.

Reads raw Coinbase BTC-USD ticks from the TickStore parquets
(data/coinbase/BTC-USD/{date}/*.parquet), builds 1-minute TIME bars and equal
$-volume DOLLAR bars over a recent window, and draws both as candlesticks. The
point of the chart: dollar bars COMPRESS in time during high activity and
STRETCH when quiet, while time bars are evenly spaced no matter what.

Run on a machine with the ticks + venv (pandas, pyarrow, matplotlib):
  .venv/bin/python scripts/plot_bars.py [hours_back] [dollar_threshold]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import date2num, DateFormatter

HOURS = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
TICKDIR = Path("data/coinbase/BTC-USD")

day_dirs = sorted(p for p in TICKDIR.glob("*") if p.is_dir())
if not day_dirs:
    print(f"No tick data under {TICKDIR} - scp it from a droplet first.")
    sys.exit(1)
files = []
for d in day_dirs[-2:]:               # last couple of day-dirs covers the window
    files += sorted(d.glob("*.parquet"))
df = pd.concat([pd.read_parquet(f, columns=["ts", "price", "size"]) for f in files],
               ignore_index=True)
df["ts"] = pd.to_datetime(df["ts"], utc=True)
df = df.sort_values("ts").reset_index(drop=True)
cut = df["ts"].max() - pd.Timedelta(hours=HOURS)
df = df[df["ts"] >= cut].reset_index(drop=True)
df["dollar"] = df["price"] * df["size"]
print(f"{len(df):,} ticks over last {HOURS:.0f}h "
      f"({df['ts'].min()} -> {df['ts'].max()})")

# --- TIME bars: 1-minute OHLC ---
tb = df.set_index("ts")["price"].resample("1min").ohlc().dropna()

# --- DOLLAR bars: close a bar each time cumulative $-volume crosses a threshold ---
# Default $50k/bar (the canonical value documented in src/data/bars.py). Pass a
# 2nd arg to override, e.g. `plot_bars.py 6 250000` for fewer, fatter bars.
thr = float(sys.argv[2]) if len(sys.argv) > 2 else 50_000.0
rows = []
o = h = l = c = ct = None
cum = 0.0
for ts, price, dol in zip(df["ts"], df["price"], df["dollar"]):
    if o is None:
        o = h = l = price
    h = max(h, price); l = min(l, price); c = price; ct = ts
    cum += dol
    if cum >= thr:
        rows.append((ct, o, h, l, c)); o = None; cum = 0.0
db = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"]).set_index("ts")
print(f"time bars (1-min): {len(tb)}   |   dollar bars (~${thr:,.0f}/bar): {len(db)}")


def candles(ax, bars, title):
    xs = date2num(bars.index.to_pydatetime())
    w = (np.median(np.diff(xs)) * 0.7) if len(xs) > 1 else 0.0005
    for x, (o_, h_, l_, c_) in zip(xs, bars[["open", "high", "low", "close"]].values):
        col = "#2ca02c" if c_ >= o_ else "#d62728"
        ax.plot([x, x], [l_, h_], color=col, lw=0.6, zorder=1)
        ax.add_patch(plt.Rectangle((x - w / 2, min(o_, c_)), w,
                                   max(abs(c_ - o_), 1e-9), color=col, zorder=2))
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(DateFormatter("%H:%M"))
    ax.set_title(title)
    ax.margins(x=0.01)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
candles(a1, tb, f"TIME bars - 1 min (n={len(tb)})")
candles(a2, db, f"DOLLAR bars - ~${thr:,.0f} each (n={len(db)})")
a1.set_ylabel("BTC price ($)")
fig.suptitle(f"BTC: time bars vs dollar bars - last {HOURS:.0f}h "
             "(dollar bars cluster where volume is high)")
fig.tight_layout()
out = Path("data/btc_bars_compare.png")
fig.savefig(out, dpi=120)
print("saved ->", out)
