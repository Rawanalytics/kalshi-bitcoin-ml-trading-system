"""Quick visualization of dollar bars for BTC ticks.

Produces a 3-panel PNG saved to dollar_bars_chart.png:
  Top:    Price line over time, with dollar-bar boundaries marked
  Middle: Bar duration distribution (how many seconds each bar covers)
  Bottom: Bars per hour over time (shows activity-density)

Usage: python -m scripts.plot_dollar_bars [--hours 6]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from src.data.tick_store import TickStore
from src.data.bars import dollar_bars


def main(hours: int) -> None:
    print(f"Loading {hours} hours of BTC ticks (from latest available data)...")
    # Find the latest date directory we have data for, since real-time clock
    # may be ahead of our backfill cutoff.
    base = Path("data/coinbase/BTC-USD")
    date_dirs = sorted([d for d in base.iterdir() if d.is_dir()])
    if not date_dirs:
        print("No BTC tick data found. Run backfill_coinbase first.")
        return
    # Use the second-to-last date dir as the end - backfill may have ended
    # mid-day on the latest dir, so the previous day is more reliably full.
    pick = date_dirs[-2] if len(date_dirs) >= 2 else date_dirs[-1]
    end = pd.Timestamp(f"{pick.name} 23:59:59", tz="UTC")
    start = end - pd.Timedelta(hours=hours)
    print(f"  window: {start} -> {end}")
    store = TickStore(Path("data"), exchange="coinbase", product="BTC-USD")
    ticks = store.read_range(start, end).sort_values("ts").reset_index(drop=True)
    print(f"  {len(ticks):,} ticks")

    bars = dollar_bars(ticks, 50_000)
    bars_sorted = bars.sort_values("close_ts").reset_index(drop=True)
    print(f"  {len(bars_sorted):,} dollar bars built")

    bars_sorted["close_ts"] = pd.to_datetime(bars_sorted["close_ts"], utc=True)
    bars_sorted["open_ts"] = pd.to_datetime(bars_sorted["open_ts"], utc=True)
    bars_sorted["duration_s"] = (
        bars_sorted["close_ts"] - bars_sorted["open_ts"]
    ).dt.total_seconds()

    fig, axes = plt.subplots(3, 1, figsize=(14, 11), gridspec_kw={"height_ratios": [3, 1, 1]})

    # --- Panel 1: Price ---
    ax1 = axes[0]
    if len(bars_sorted) <= 5000:
        # Few enough bars - draw OHLC sticks
        for _, b in bars_sorted.iterrows():
            color = "#2ca02c" if b["close"] >= b["open"] else "#d62728"
            ts = b["close_ts"]
            ax1.plot([ts, ts], [b["low"], b["high"]], color=color, linewidth=0.6, alpha=0.8)
            ax1.plot([ts, ts], [b["open"], b["close"]], color=color, linewidth=2.0, alpha=0.9)
    else:
        # Too many bars for OHLC - use line plot of close price
        ax1.plot(bars_sorted["close_ts"], bars_sorted["close"], linewidth=0.6, color="#1f77b4")
    ax1.set_ylabel("BTC price ($)")
    ax1.set_title(f"BTC dollar bars ($50K threshold), last {hours}h - {len(bars_sorted):,} bars")
    if hours > 48:
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    else:
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax1.grid(True, alpha=0.3)

    # --- Panel 2: Bar duration distribution ---
    ax2 = axes[1]
    durations = bars_sorted["duration_s"].to_numpy()
    ax2.hist(durations, bins=60, color="#1f77b4", alpha=0.7, edgecolor="white")
    ax2.axvline(np.median(durations), color="red", linestyle="--", linewidth=1, label=f"median: {np.median(durations):.1f}s")
    ax2.axvline(np.mean(durations), color="orange", linestyle="--", linewidth=1, label=f"mean: {np.mean(durations):.1f}s")
    ax2.set_xlabel("Bar duration (seconds)")
    ax2.set_ylabel("Count of bars")
    ax2.set_title("Time each $50K bar covered (volatility-adaptive: short = fast trading, long = quiet)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    # Cap x-axis if there's a long tail
    p99 = np.percentile(durations, 99)
    ax2.set_xlim(0, max(60, p99))

    # --- Panel 3: Bars per hour (activity density) ---
    ax3 = axes[2]
    bars_per_hour = bars_sorted.set_index("close_ts").resample("1h").size()
    ax3.bar(bars_per_hour.index, bars_per_hour.values, width=pd.Timedelta(hours=1).to_pytimedelta(),
            align="edge", color="#1f77b4", alpha=0.6, edgecolor="black")
    ax3.set_ylabel("Bars/hour")
    ax3.set_xlabel("Time (UTC)")
    ax3.set_title("Dollar bars per hour - higher = more BTC trading activity")
    if hours > 48:
        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    else:
        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    out = Path("dollar_bars_chart.png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    print(f"\nChart saved to: {out.absolute()}")
    print("Open the PNG to view.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=6, help="Hours of recent BTC data to chart")
    args = ap.parse_args()
    main(hours=args.hours)
