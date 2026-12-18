#!/usr/bin/env python3
"""Check of the recorded outcomes against the results that Kalshi publishes.

The engine did not read the exchange's result. It recorded YES as the winner of
a market when the last traded price in its data for the market was 50 cents or
more (src/storage/settlements_store.py). This script compares the recorded
outcomes with Kalshi's published results. Then it shows where the markets with
a different winner fall: in the forward check, in the test windows of the
walk-forward test, and in the fills (docs/walk_forward_evaluation.md and
docs/simulator_audit.md).

Data: data/settlements_unified.sqlite, the recorded outcomes.
      Kalshi's public market data, which needs no login. The results are saved
      in data/kalshi_published_results.json, so a second run does not download
      them again.

Usage (repo root):
  python3 scripts/check_recorded_outcomes.py
  python3 scripts/check_recorded_outcomes.py --refresh     download again
"""
from __future__ import annotations

import argparse, json, os, sqlite3, sys, time, urllib.parse, urllib.request
import pandas as pd

sys.path.insert(0, "scripts")
from harness import CandleStore, SETTLE_DB

URL = "https://api.elections.kalshi.com/trade-api/v2/historical/markets"
SAVED = "data/kalshi_published_results.json"
PRED_DB = "data/A_v12_predictions_final.sqlite"
FILL_DBS = [
    ("paper engine", "data/A_paper_trade_final.sqlite"),
    ("real money, first period", "data/B_backup_20260702/kalshi-btc/data/paper_trade.PRE_RETEST_20260614_030422.sqlite"),
    ("real money, second period", "data/B_backup_20260702/kalshi-btc/data/paper_trade.sqlite"),
]
# The first day of the five test windows of scripts/gate_experiment.py. Each window is 3 days.
TEST_WINDOWS = ["2026-05-28", "2026-05-31", "2026-06-03", "2026-06-09", "2026-06-12"]


def read_only(path: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def published_results(tickers: set, refresh: bool) -> dict:
    """Kalshi lists the closed markets of a series newest first, 1,000 per page."""
    if os.path.exists(SAVED) and not refresh:
        with open(SAVED) as f:
            return json.load(f)
    found, cursor = {}, None
    for page in range(1, 201):
        query = {"series_ticker": "KXBTC15M", "limit": 1000}
        if cursor:
            query["cursor"] = cursor
        with urllib.request.urlopen(f"{URL}?{urllib.parse.urlencode(query)}", timeout=30) as resp:
            body = json.load(resp)
        markets = body.get("markets", [])
        for m in markets:
            if m["ticker"] in tickers:
                found[m["ticker"]] = {"result": m.get("result"), "close_time": m.get("close_time")}
        print(f"  page {page}: {len(found)} of {len(tickers)} markets found")
        cursor = body.get("cursor")
        if len(found) == len(tickers) or not markets or not cursor:
            break
        time.sleep(0.5)
    with open(SAVED, "w") as f:
        json.dump(found, f)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="download the published results again")
    args = ap.parse_args()

    # 1. The recorded outcomes against the published results
    recorded = {t: (int(yes_won), source) for t, yes_won, source in read_only(SETTLE_DB).execute(
        "SELECT market_ticker, yes_won, source FROM settlements")}
    published = published_results(set(recorded), args.refresh)
    known = [t for t in recorded if published.get(t, {}).get("result") in ("yes", "no")]
    differ = sorted(t for t in known if (published[t]["result"] == "yes") != bool(recorded[t][0]))
    print(f"recorded outcomes: {len(recorded)} | with a published result: {len(known)}")
    print(f"same winner: {len(known) - len(differ)} | different winner: {len(differ)} "
          f"({100 * len(differ) / len(known):.2f}%)")
    for source in sorted({s for _, s in recorded.values()}):
        n = sum(1 for t in known if recorded[t][1] == source)
        d = sum(1 for t in differ if recorded[t][1] == source)
        print(f"  outcomes recorded from '{source}': {n} | different winner: {d}")

    # 2. The forward check: the logged markets with an outcome in the paper engine's database
    logged = {r[0] for r in read_only(PRED_DB).execute("SELECT DISTINCT market_ticker FROM shadow_signals")}
    settled = {r[0] for r in read_only(FILL_DBS[0][1]).execute("SELECT market_ticker FROM settlements")}
    forward = logged & settled
    print(f"\nforward check: {len(forward)} markets | different winner: {len(forward & set(differ))}")

    # 3. The walk-forward test. It uses a market only if it has an outcome and at least 6 candle rows,
    #    and it takes the time of the last candle as the market's close.
    store = CandleStore()
    last_candle = {}
    for t in sorted(set(store.index) & set(recorded)):
        df = store.market(t)
        if df is not None and len(df) >= 6:
            last_candle[t] = df.end_period_ts.iloc[-1]
    print("\nwalk-forward test, markets in the five test windows:")
    where, n_test = {}, 0
    for i, day in enumerate(TEST_WINDOWS, 1):
        start = pd.Timestamp(day, tz="UTC")
        inside = {t for t, ts in last_candle.items() if start <= ts < start + pd.Timedelta(days=3)}
        for t in inside:
            where[t] = f"test window {i}"
        n_test += len(inside)
        print(f"  window {i}, from {day}: {len(inside)} markets | different winner: {len(inside & set(differ))}")
    print(f"  all five windows: {n_test} markets | different winner: {sum(1 for t in differ if t in where)}")

    # 4. The fills in the markets with a different winner
    print("\nfills in the markets with a different winner:")
    for name, db in FILL_DBS:
        counts = read_only(db).execute("SELECT market_ticker, COUNT(*) FROM fills GROUP BY market_ticker").fetchall()
        n_all = sum(n for _, n in counts)
        n_differ = sum(n for t, n in counts if t in differ)
        print(f"  {name}: {n_differ} of {n_all} fills")

    # 5. The markets one by one
    print("\nthe markets with a different winner:")
    print("  ticker | recorded | published | candle rows | minutes from the last candle to the close | walk-forward test")
    for t in differ:
        df = store.market(t)
        rows = 0 if df is None else len(df)
        gap = "-"
        if rows:
            close = pd.Timestamp(published[t]["close_time"])
            gap = f"{(close - df.end_period_ts.iloc[-1]).total_seconds() / 60:.0f}"
        if t in where:
            place = where[t]
        elif t in last_candle:
            place = "not in a test window"
        else:
            place = "not used (fewer than 6 candle rows)"
        print(f"  {t} | {'yes' if recorded[t][0] else 'no'} | {published[t]['result']} | {rows} | {gap} | {place}")


if __name__ == "__main__":
    sys.exit(main())
