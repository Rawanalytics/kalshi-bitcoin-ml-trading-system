#!/usr/bin/env python3
"""Test the feature-warmup-gate premise from EXISTING data (no new run needed).

Premise: trades placed on COLD feature vectors -- early in each 15-min market,
before per-market warmup features (whale history, signed-vol, per-market state)
fill in -- are worse than trades on warm vectors. We don't have n_features_real
per fill, but market AGE is a proxy (engine relaunches each market; warmup starts
cold and fills in over the first minutes).

Kalshi BTC tickers encode the close time in US/EASTERN; fills are UTC. We convert
ET->UTC before computing market age.

CAVEAT: only ~32 settled markets, and settlement outcome is PER MARKET (all fills
on a market share one win/loss). So the per-market view (one vote per market) is
the right cut; the per-fill view is shown but is dominated by high-volume markets.
This is a suggestive look, not a decisive test -- the decisive test needs fresh
shadow-mode collection across hundreds of markets.

Run on the droplet:  cd /root/kalshi-btc && python3 scripts/analyze_fill_edge_by_market_age.py
"""
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone, timedelta

try:
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/New_York")
except Exception:
    ET = timezone(timedelta(hours=-4))  # EDT fallback (all current data is summer 2026)

DB = sys.argv[1] if len(sys.argv) > 1 else "data/paper_trade.sqlite"
MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
          "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}
BUCKETS = [(0, 3), (3, 6), (6, 9), (9, 16)]


def close_ts_utc(t):
    # KXBTC15M-26JUN111800-00 -> 2026-06-11 18:00 ET -> 22:00 UTC
    try:
        mid = t.split("-")[1]
        dt_et = datetime(2000 + int(mid[0:2]), MONTHS[mid[2:5]],
                         int(mid[5:7]), int(mid[7:9]), int(mid[9:11]), tzinfo=ET)
        return dt_et.astimezone(timezone.utc)
    except Exception:
        return None


def bucket_for(age):
    for lo, hi in BUCKETS:
        if lo <= age < hi:
            return (lo, hi)
    return None


def won(side, yes_won):
    s = (side or "").lower()
    if s == "no":
        return yes_won == 0
    if s == "yes":
        return yes_won == 1
    return None


con = sqlite3.connect(DB)
settle = {r[0]: r[1] for r in con.execute("select market_ticker, yes_won from settlements")}

per_fill = {}                    # bucket -> [n, hits, edge_c_weighted, contracts, {markets}]
per_market = {}                  # ticker -> {ages:[], sides:Counter, yes_won}
ages_all = []
skipped = 0
for ts_s, tk, side, action, contracts, price_c in con.execute(
        "select ts, market_ticker, side, action, contracts, price_cents from fills"):
    yes_won = settle.get(tk)
    close = close_ts_utc(tk)
    try:
        ft = datetime.fromisoformat(ts_s)
    except Exception:
        ft = None
    if yes_won is None or close is None or ft is None:
        skipped += 1
        continue
    age = (ft - (close - timedelta(minutes=15))).total_seconds() / 60.0
    ages_all.append(age)
    w = won(side, yes_won)
    b = bucket_for(age)
    if b is None or w is None:
        skipped += 1
        continue
    edge_c = (100 if w else 0) - (price_c or 0)
    c = contracts or 0
    rec = per_fill.setdefault(b, [0, 0, 0.0, 0, set()])
    rec[0] += 1; rec[1] += 1 if w else 0; rec[2] += edge_c * c; rec[3] += c; rec[4].add(tk)
    m = per_market.setdefault(tk, {"ages": [], "sides": Counter(), "yes_won": yes_won})
    m["ages"].append(age); m["sides"][(side or "").lower()] += 1

print("DB:", DB, "| settled markets:", len(settle), "| skipped fills:", skipped)
if ages_all:
    ages_all.sort()
    print("fill age (min): min=%.1f  median=%.1f  max=%.1f" %
          (ages_all[0], ages_all[len(ages_all)//2], ages_all[-1]))

print("\n--- PER-FILL (dominated by high-volume markets; watch 'mkts') ---")
print(f"{'age(min)':>10} | {'fills':>6} | {'mkts':>5} | {'hit%':>6} | {'edge c/contract':>16}")
print("-" * 60)
for b in BUCKETS:
    rec = per_fill.get(b)
    if not rec or rec[0] == 0:
        print(f"{b[0]:>2}-{b[1]:<2}    | {'(none)':>6}")
        continue
    n, hits, ew, contr, mkts = rec
    edge = ew / contr if contr else float("nan")
    print(f"{b[0]:>2}-{b[1]:<2}    | {n:>6} | {len(mkts):>5} | {100.0*hits/n:>5.1f}% | {edge:>+15.2f}")

# Per-market: one vote per market, bucketed by its EARLIEST fill age.
print("\n--- PER-MARKET (one vote per market by earliest fill age; the right cut) ---")
pm = {}   # bucket -> [n_markets, n_won]
for tk, m in per_market.items():
    earliest = min(m["ages"])
    b = bucket_for(earliest)
    if b is None:
        continue
    dom_side = m["sides"].most_common(1)[0][0]
    w = won(dom_side, m["yes_won"])
    rec = pm.setdefault(b, [0, 0])
    rec[0] += 1; rec[1] += 1 if w else 0
print(f"{'entry age':>10} | {'markets':>7} | {'won':>4} | {'hit%':>6}")
print("-" * 40)
for b in BUCKETS:
    rec = pm.get(b)
    if not rec or rec[0] == 0:
        print(f"{b[0]:>2}-{b[1]:<2}    | {'(none)':>7}")
        continue
    n, w = rec
    print(f"{b[0]:>2}-{b[1]:<2}    | {n:>7} | {w:>4} | {100.0*w/n:>5.1f}%")

print("\nIf early-entry markets win less than late-entry, cold vectors hurt ->")
print("gate worth A/B-ing. If hit% is ~50% everywhere (or uniformly poor), the edge")
print("itself is the problem. EITHER WAY n is tiny (~32 markets) -- suggestive only;")
print("a real verdict needs fresh shadow-mode collection over hundreds of markets.")
