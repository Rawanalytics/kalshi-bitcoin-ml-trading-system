#!/usr/bin/env python3
"""Realistic-fill harness (docs/simulator_audit.md).

Prices a stream of signals at real Kalshi quotes, the bid and ask of the
per-minute candles. It charges taker fees and a haircut and grades the trades
on the recorded settlements. It does not simulate fills.

Acceptance mode replays recorded fills and compares the harness price with
(a) the paper fill prices of engine A, which measures the bias of the simulator
(b) the real fills of engine B, which tests the harness against reality. The
    aim was an error of 1 to 2 cents, with the harness on the expensive side.

Usage (repo root):
  python3 scripts/harness.py acceptance
"""
from __future__ import annotations

import glob, math, os, random, sqlite3, sys
from bisect import bisect_left
import pandas as pd

CANDLE_DIRS = ["data/A_candles_backup", "data/B_backup_20260702/kalshi-btc/data/kalshi/candles"]
SETTLE_DB = "data/settlements_unified.sqlite"
HAIRCUT_C = 1  # extra slippage penalty on every fill, cents
random.seed(42)


class CandleStore:
    def __init__(self, dirs=CANDLE_DIRS):
        self.index = {}
        for d in dirs:
            for f in glob.glob(f"{d}/*/*.parquet"):
                self.index.setdefault(os.path.basename(f)[:-8], f)
        self._cache = {}

    def market(self, ticker: str) -> pd.DataFrame | None:
        if ticker not in self.index:
            return None
        if ticker not in self._cache:
            df = pd.read_parquet(self.index[ticker]).sort_values("end_period_ts").reset_index(drop=True)
            self._cache[ticker] = df
            if len(self._cache) > 400:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[ticker]

    def quote_at(self, ticker: str, ts: pd.Timestamp, conservative: bool = True):
        """Return dict with executable yes_bid/yes_ask for the minute containing ts, else None."""
        df = self.market(ticker)
        if df is None or df.empty:
            return None
        ends = df["end_period_ts"].tolist()
        i = bisect_left(ends, ts)          # first row whose end_period_ts >= ts
        if i >= len(df):
            return None
        row = df.iloc[i]
        if (row.end_period_ts - ts).total_seconds() > 120:
            return None                     # no candle near the signal
        yb, ya = int(row.yes_bid_close), int(row.yes_ask_close)
        if conservative:
            yb = min(yb, int(row.yes_bid_open))
            ya = max(ya, int(row.yes_ask_open))
        if yb <= 1 and ya >= 99:
            return {"empty": True}
        return {"empty": False, "yes_bid": yb, "yes_ask": ya}

    def no_ask_at(self, ticker, ts, conservative=True):
        q = self.quote_at(ticker, ts, conservative)
        if q is None or q["empty"]:
            return None
        return min(99, 100 - q["yes_bid"] + HAIRCUT_C)

    def yes_ask_at(self, ticker, ts, conservative=True):
        q = self.quote_at(ticker, ts, conservative)
        if q is None or q["empty"]:
            return None
        return min(99, q["yes_ask"] + HAIRCUT_C)


def taker_fee_c(price_c: int) -> int:
    p = price_c / 100.0
    return math.ceil(7.0 * p * (1.0 - p))


def settlements() -> dict:
    con = sqlite3.connect(f"file:{SETTLE_DB}?mode=ro", uri=True)
    return {r[0]: int(r[1]) for r in con.execute("SELECT market_ticker, yes_won FROM settlements")}


def pnl_per_contract_c(side: str, entry_c: int, yes_won: int) -> float:
    fee = taker_fee_c(entry_c)
    won = (side == "yes") == bool(yes_won)
    return (100 - entry_c - fee) if won else (-entry_c - fee)


def boot_ci(vals, B=2000, rng=random):
    n = len(vals)
    out = []
    for _ in range(B):
        s = [vals[rng.randrange(n)] for _ in range(n)]
        out.append(sum(s) / n)
    out.sort()
    return out[int(0.025 * B)], out[int(0.975 * B)]


def load_buy_fills(db_path: str, label: str) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    df = pd.read_sql_query(
        "SELECT ts, market_ticker, side, action, contracts, price_cents, is_maker FROM fills", con)
    df = df[df.action.str.upper().str.contains("BUY")].copy()
    df["ts"] = pd.to_datetime(df.ts, utc=True, format="ISO8601")
    df["src"] = label
    return df


def replay(fills: pd.DataFrame, store: CandleStore, settle: dict, label: str):
    print(f"\n===== {label}: {len(fills)} BUY fills =====")
    rows = []
    n_nocandle = n_empty = n_nosettle = n_empty_close = 0
    for f in fills.itertuples():
        fn = store.no_ask_at if f.side == "no" else store.yes_ask_at
        px_c = fn(f.market_ticker, f.ts, conservative=True)
        px_b = fn(f.market_ticker, f.ts, conservative=False)
        if f.market_ticker not in settle:
            n_nosettle += 1
            continue
        if px_c is None:
            q = store.quote_at(f.market_ticker, f.ts)
            if q is None:
                n_nocandle += 1
            else:
                n_empty += 1
                n_empty_close += bool(store.quote_at(f.market_ticker, f.ts, conservative=False)["empty"])
            continue
        yw = settle[f.market_ticker]
        rows.append(dict(
            tkr=f.market_ticker, ts=f.ts, side=f.side, ct=f.contracts, maker=int(f.is_maker or 0),
            rec_px=f.price_cents, h_px=px_c, b_px=px_b if px_b is not None else px_c,
            rec_pnl=pnl_per_contract_c(f.side, int(f.price_cents), yw),
            h_pnl=pnl_per_contract_c(f.side, int(px_c), yw),
            b_pnl=pnl_per_contract_c(f.side, int(px_b if px_b is not None else px_c), yw),
        ))
    print(f"matched: {len(rows)}   no-candle: {n_nocandle}   empty-book: {n_empty}   no-settlement: {n_nosettle}")
    if n_empty:
        print(f"  empty-book = no bid above 1c and no ask below 99c at the open or the close of the minute; "
              f"at the close alone: {n_empty_close} of the {n_empty}")
    if not rows:
        return
    df = pd.DataFrame(rows)
    for name, col in [("CONSERVATIVE (worse boundary +1c)", "h_px"), ("BASE (bid_close +1c)", "b_px")]:
        diff = df[col] - df.rec_px
        print(f"{name}: diff mean {diff.mean():+.2f}  median {diff.median():+.1f}  "
              f"p10 {diff.quantile(.1):+.1f}  p90 {diff.quantile(.9):+.1f}  MAE {diff.abs().mean():.2f}  "
              f"within +/-2c: {100 * (diff.abs() <= 2).mean():.0f}%")
    for side in ("no", "yes"):
        d = df[df.side == side]
        if len(d):
            print(f"  {side.upper():3s} (n={len(d)}): diff cons {(d.h_px - d.rec_px).mean():+.2f}c / base {(d.b_px - d.rec_px).mean():+.2f}c | "
                  f"EV@rec {d.rec_pnl.mean():+.2f} -> EV@cons {d.h_pnl.mean():+.2f} / EV@base {d.b_pnl.mean():+.2f} c/ct")
    for mk, name in ((0, "taker"), (1, "maker")):
        d = df[df.maker == mk]
        if len(d):
            print(f"  {name} (n={len(d)}): diff cons {(d.h_px - d.rec_px).mean():+.2f}c / base {(d.b_px - d.rec_px).mean():+.2f}c | "
                  f"EV@rec {d.rec_pnl.mean():+.2f} -> EV@cons {d.h_pnl.mean():+.2f} / EV@base {d.b_pnl.mean():+.2f} c/ct")
    mkt = df.groupby("tkr").apply(lambda g: (g.h_pnl * g.ct).sum() / g.ct.sum(), include_groups=False)
    lo, hi = boot_ci(mkt.tolist())
    print(f"market-level EV@cons: {mkt.mean():+.2f} c/ct over {len(mkt)} markets, 95% CI [{lo:+.1f},{hi:+.1f}]")
    # the same market-level value at the recorded prices and at base pricing
    # (own random generator, so the interval printed above stays the same)
    rng = random.Random(42)
    for name, col in [("rec", "rec_pnl"), ("base", "b_pnl")]:
        m2 = df.groupby("tkr").apply(lambda g: (g[col] * g.ct).sum() / g.ct.sum(), include_groups=False)
        lo2, hi2 = boot_ci(m2.tolist(), rng=rng)
        print(f"market-level EV@{name}: {m2.mean():+.2f} c/ct over {len(m2)} markets, 95% CI [{lo2:+.1f},{hi2:+.1f}]")
    return df


def error_split(df: pd.DataFrame):
    """Harness price minus recorded price, split by the recorded price.

    The fills table stores whole cents, so a fill below 1 cent is recorded at 0 cents.
    Such fills are easy to match, and they are shown apart from the fills at 1 cent or more.
    """
    real = df[df.rec_px >= 1]
    groups = [("all fills", df), ("recorded at 0c (below 1 cent)", df[df.rec_px == 0]),
              ("recorded at 1c or more", real),
              ("  of them YES", real[real.side == "yes"]), ("  of them NO", real[real.side == "no"])]
    for name, d in groups:
        if not len(d):
            continue
        print(f"  {name}: n={len(d)} in {d.tkr.nunique()} markets, recorded price {d.rec_px.min():.0f}c to {d.rec_px.max():.0f}c")
        for pname, col in [("base", "b_px"), ("cons", "h_px")]:
            e = d[col] - d.rec_px
            print(f"      {pname}: diff mean {e.mean():+.2f}  median {e.median():+.1f}  min {e.min():+.0f}  max {e.max():+.0f}  "
                  f"within 1c: {(e.abs() <= 1).sum()}  within 2c: {(e.abs() <= 2).sum()}  harness cheaper: {(e < 0).sum()}")


def main():
    store = CandleStore()
    settle = settlements()
    print(f"candle index: {len(store.index)} markets | settlements: {len(settle)} | haircut: +{HAIRCUT_C}c")

    # (a) A paper fills -> measurement of the simulator's bias
    a = load_buy_fills("data/A_paper_trade_final.sqlite", "A_paper")
    replay(a, store, settle, "A paper fills (bias check: expect harness >> recorded)")

    # (b) B real live fills (pre-retest era overlaps candle coverage) -> fill-model accuracy
    b_pre = load_buy_fills("data/B_backup_20260702/kalshi-btc/data/paper_trade.PRE_RETEST_20260614_030422.sqlite", "B_pre")
    df_b = replay(b_pre, store, settle, "B REAL live fills (accuracy check: want small |diff|, bias >= 0)")
    if df_b is not None and len(df_b):
        err = (df_b.h_px - df_b.rec_px)
        print(f"  -> fill-model error vs REALITY: mean {err.mean():+.2f}c  MAE {err.abs().mean():.2f}c  "
              f"within +/-2c: {100 * (err.abs() <= 2).mean():.0f}%")
        error_split(df_b)

    # (c) B live-retest fills (mostly after candle coverage; expect low match rate - reported for completeness)
    b_live = load_buy_fills("data/B_backup_20260702/kalshi-btc/data/paper_trade.sqlite", "B_live")
    replay(b_live, store, settle, "B live-retest fills (coverage mostly ends 06-14; low match expected)")


if __name__ == "__main__":
    sys.exit(main())
