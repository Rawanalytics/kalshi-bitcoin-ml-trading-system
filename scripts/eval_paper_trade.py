"""Evaluate a paper-trading run against v12 live-eval criteria.

Reads data/paper_trade.sqlite + data/kalshi/candles/ to compute:
    - per-fill realized PnL (in cents) for SETTLED markets only
    - bootstrap 95% CI on mean per-fill PnL
    - breakdowns by is_maker, side, UTC session
    - cap-enforcement audit (max exposure per market+side)

Usage:
    python -m scripts.eval_paper_trade
    python -m scripts.eval_paper_trade --since 2026-05-10T22:00:00
    python -m scripts.eval_paper_trade --strategy v12_model

Output is plain-text to stdout. Pipe to a file if you want to archive
(`python -m scripts.eval_paper_trade > eval_$(date +%Y%m%dT%H%M).txt`).

The decision rule was fixed before the run. This script computes
the metrics; the rule is then applied to them.
"""

from __future__ import annotations

import argparse
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

# Kalshi prod public market-data endpoints (no auth required, same as backfill)
KALSHI_PROD_BASE = "https://api.elections.kalshi.com/trade-api/v2"
ET = ZoneInfo("America/New_York")


# ----- settlement lookup ---------------------------------------------------


def _yes_won_from_candle(parquet_path: Path) -> bool | None:
    """Return True/False if the candle's final yes_close indicates a YES win.

    Returns None if the parquet is unreadable or has no usable close value.
    A YES win is yes_close >= 50 (Kalshi convention: yes_close = $1.00 means
    YES settled true, $0.00 means false).
    """
    try:
        df = pd.read_parquet(parquet_path)
        if df.empty:
            return None
        last = df.iloc[-1]
        last_yes = last.get("yes_close")
        if pd.isna(last_yes):
            last_yes = last.get("yes_bid_close") or last.get("yes_ask_close")
        if pd.isna(last_yes):
            return None
        return bool(last_yes >= 50)
    except Exception:
        return None


def _parse_close_ts_from_ticker(ticker: str) -> datetime | None:
    """Reverse of construct_ticker - extract UTC close_ts from a KXBTC15M ticker.

    e.g., KXBTC15M-26MAY091745-45 -> 2026-05-09 17:45 ET -> UTC equivalent.
    Returns None on parse failure.
    """
    try:
        body = ticker.split("-")[1]   # e.g., 26MAY091745
        yy = "20" + body[:2]
        mmm = body[2:5]
        dd = body[5:7]
        hh = body[7:9]
        mm = body[9:11]
        et_dt = datetime.strptime(f"{yy}{mmm}{dd}{hh}{mm}", "%Y%b%d%H%M")
        et_aware = et_dt.replace(tzinfo=ET)
        return et_aware.astimezone(timezone.utc)
    except Exception:
        return None


def _cache_candles_to_disk(
    candles: list[dict], ticker: str, close_ts: datetime, candles_root: Path
) -> None:
    """Write fetched candles to local parquet matching backfill format.

    Best-effort: any failure is swallowed so caching never breaks the eval.
    Subsequent evals will find the file locally and skip the API entirely.
    """
    try:
        # Defer import so eval can run even if backfill module has issues.
        from scripts.backfill_kalshi_candles import (
            candle_to_row, write_market_parquet,
        )
        rows = [candle_to_row(c, ticker) for c in candles]
        write_market_parquet(rows, ticker, candles_root, close_ts)
    except Exception:
        pass   # caching is best-effort; eval continues either way


def _fetch_yes_won_from_api(
    ticker: str,
    client: httpx.Client,
    *,
    candles_root: Path | None = None,
    max_retries: int = 1,
    retry_backoff_s: float = 5.0,
) -> bool | None:
    """Hit Kalshi's public candles API for `ticker` and return whether YES won.

    Mirrors the backfill script's URL structure. No auth required.

    On 429 (rate limit): retries once with `retry_backoff_s` sleep, matching
    the backfill script's pattern. Returns None on any final failure (404,
    network error, parse error, missing yes_close).

    On success, also writes the candles to local parquet under `candles_root`
    if provided - caches so future evals find the file locally and skip the
    API call entirely. Speeds up repeated evals + reduces our Kalshi API load.
    """
    close_ts = _parse_close_ts_from_ticker(ticker)
    if close_ts is None:
        return None
    start_ts = int(close_ts.timestamp()) - 16 * 60
    end_ts = int(close_ts.timestamp()) + 60
    url = f"{KALSHI_PROD_BASE}/series/KXBTC15M/markets/{ticker}/candlesticks"

    resp = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.get(
                url,
                params={"start_ts": start_ts, "end_ts": end_ts, "period_interval": 1},
                timeout=10.0,
            )
        except Exception:
            return None
        # 429 is the only status we retry on; everything else (incl 404) is final.
        if resp.status_code == 429 and attempt < max_retries:
            time.sleep(retry_backoff_s)
            continue
        break

    if resp is None or resp.status_code != 200:
        return None
    try:
        candles = resp.json().get("candlesticks", []) or []
    except Exception:
        return None
    if not candles:
        return None

    # Find yes_won by walking candles from the end. First usable close wins.
    yes_won: bool | None = None
    for c in reversed(candles):
        price = c.get("price") or {}
        close_str = price.get("close_dollars") or price.get("previous_dollars")
        if close_str is None:
            continue
        try:
            close_cents = int(round(float(close_str) * 100))
            yes_won = bool(close_cents >= 50)
            break
        except (ValueError, TypeError):
            continue
    if yes_won is None:
        return None

    # Cache the fetched candles to disk so future evals find them locally.
    if candles_root is not None:
        _cache_candles_to_disk(candles, ticker, close_ts, candles_root)

    return yes_won


def _load_settlements(
    tickers: list[str], candles_root: Path, *, use_api_fallback: bool = True
) -> dict[str, bool]:
    """For each ticker, find its candle parquet and read the final yes_close.

    If `use_api_fallback` is True (default), any ticker not found locally is
    fetched from Kalshi's public candles API in-process. This eliminates the
    need to run `backfill_kalshi_candles` before each eval - missing data is
    auto-fetched. The result is NOT cached to disk; re-running the backfill
    script is still the way to permanently store candles locally.
    """
    out: dict[str, bool] = {}
    by_stem: dict[str, Path] = {}
    if candles_root.is_dir():
        all_paths = list(candles_root.glob("*/*.parquet"))
        by_stem = {p.stem: p for p in all_paths}

    missing: list[str] = []
    for tkr in tickers:
        p = by_stem.get(tkr)
        if p is None:
            missing.append(tkr)
            continue
        won = _yes_won_from_candle(p)
        if won is not None:
            out[tkr] = won
        else:
            missing.append(tkr)

    if not use_api_fallback or not missing:
        return out

    # API fallback: fetch the missing ones inline. Use a shared client so we
    # benefit from keep-alive on consecutive requests. Successfully-fetched
    # candles are also cached to disk under `candles_root` so future evals
    # find them locally without re-fetching.
    print(f"  API fallback: fetching {len(missing)} missing tickers from Kalshi...")
    n_fetched = 0
    with httpx.Client() as client:
        for tkr in missing:
            won = _fetch_yes_won_from_api(
                tkr, client, candles_root=candles_root
            )
            if won is not None:
                out[tkr] = won
                n_fetched += 1
    print(f"  API fallback: resolved {n_fetched} of {len(missing)} missing settlements.")
    return out


# ----- PnL per fill --------------------------------------------------------


def _per_fill_pnl_cents(row: pd.Series, yes_won: bool) -> float:
    """Realized PnL in cents for one fill, given the market settled yes_won.

    Entry side semantics (paper engine emits action='buy' on the chosen side):
        BUY YES at price p:  paid p cents + fee. Payoff = 100 if yes_won else 0.
        BUY NO  at price p:  paid p cents + fee. Payoff = 100 if not yes_won else 0.
    """
    price = float(row["price_cents"])
    fee = float(row["fee_cents"])
    contracts = float(row["contracts"])
    won_my_side = (row["side"] == "yes" and yes_won) or (row["side"] == "no" and not yes_won)
    payoff = 100.0 if won_my_side else 0.0
    pnl_per_contract = payoff - price - fee
    return pnl_per_contract * contracts


# ----- bootstrap CI --------------------------------------------------------


def _bootstrap_ci(x: np.ndarray, n_resamples: int = 10_000, alpha: float = 0.05) -> tuple[float, float, float]:
    """Return (mean, lo, hi) of percentile bootstrap CI on the mean of x."""
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(42)
    means = rng.choice(x, size=(n_resamples, len(x)), replace=True).mean(axis=1)
    return float(np.mean(x)), float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


# ----- session bucket ------------------------------------------------------


def _session_of(ts: pd.Timestamp) -> str:
    """Crude session bucket by UTC hour."""
    h = ts.hour
    if 0 <= h < 7:
        return "asia"
    if 7 <= h < 14:
        return "eu"
    return "us"


# ----- formatting ----------------------------------------------------------


@dataclass
class GroupStats:
    label: str
    n: int
    mean: float
    lo: float
    hi: float


def _stats(label: str, pnl: np.ndarray) -> GroupStats:
    m, lo, hi = _bootstrap_ci(pnl)
    return GroupStats(label, len(pnl), m, lo, hi)


def _print_table(title: str, rows: list[GroupStats]) -> None:
    print(f"\n{title}")
    print("-" * 64)
    print(f"  {'group':<18} {'n':>6}  {'mean':>9}  {'95% CI lo':>11}  {'95% CI hi':>11}")
    for r in rows:
        print(f"  {r.label:<18} {r.n:>6}  {r.mean:>+9.3f}  {r.lo:>+11.3f}  {r.hi:>+11.3f}")


# ----- main ----------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=Path("data/paper_trade.sqlite"))
    ap.add_argument("--candles", type=Path, default=Path("data/kalshi/candles"))
    ap.add_argument("--since", type=str, default=None,
                    help="ISO8601 UTC; only include fills with ts >= this")
    ap.add_argument("--strategy", type=str, default=None,
                    help="Only include fills with this strategy name")
    args = ap.parse_args()

    if not args.db.exists():
        print(f"[err] {args.db} not found - no fills yet.")
        return

    # --- read fills ---
    conn = sqlite3.connect(str(args.db))
    where: list[str] = []
    params: list = []
    if args.since:
        where.append("ts >= ?")
        params.append(args.since)
    if args.strategy:
        where.append("strategy = ?")
        params.append(args.strategy)
    sql = "SELECT * FROM fills"
    if where:
        sql += " WHERE " + " AND ".join(where)
    df = pd.read_sql_query(sql, conn, params=params)
    conn.close()

    if df.empty:
        print("[warn] no fills in window. Run engine longer.")
        return

    df["ts"] = pd.to_datetime(df["ts"], utc=True)

    print(f"# eval_paper_trade - {datetime.now(timezone.utc).isoformat()}")
    print(f"  db:        {args.db}")
    print(f"  fills:     {len(df)}")
    print(f"  markets:   {df['market_ticker'].nunique()}")
    print(f"  range:     {df['ts'].min().isoformat()}  ->  {df['ts'].max().isoformat()}")
    print(f"  strategies: {sorted(df['strategy'].dropna().unique().tolist())}")

    # --- cap audit (does not require settlements) ---
    expo = (
        df.assign(exposure_usd=lambda d: d["contracts"] * d["price_cents"] / 100.0)
          .groupby(["market_ticker", "side"])["exposure_usd"].sum().reset_index()
          .sort_values("exposure_usd", ascending=False)
    )
    print("\n## cap audit (per market x side)")
    print(f"  max:     ${expo['exposure_usd'].max():.2f}  (cap target $10)")
    print(f"  >$10.50: {int((expo['exposure_usd'] > 10.5).sum())} of {len(expo)} groups")
    if len(expo) > 0:
        print("  top 5:")
        for _, row in expo.head(5).iterrows():
            print(f"    {row['market_ticker']:<28} {row['side']:<4} ${row['exposure_usd']:>7.2f}")

    # --- settlement lookup ---
    markets = df["market_ticker"].unique().tolist()
    settlements = _load_settlements(markets, args.candles)
    print(f"\n## settlement coverage")
    print(f"  markets in fills:     {len(markets)}")
    print(f"  settled (in candles): {len(settlements)}")
    print(f"  unsettled / unknown:  {len(markets) - len(settlements)}")

    if not settlements:
        print("\n[warn] no settled markets yet - PnL not computable. Try again after markets close.")
        return

    df_settled = df[df["market_ticker"].isin(settlements)].copy()
    if df_settled.empty:
        print("[warn] no fills in settled markets yet.")
        return

    df_settled["yes_won"] = df_settled["market_ticker"].map(settlements)
    df_settled["pnl_cents"] = df_settled.apply(
        lambda r: _per_fill_pnl_cents(r, bool(r["yes_won"])), axis=1
    )
    # per-CONTRACT PnL for fair comparison to backtest's +2.45c/fill
    df_settled["pnl_per_contract_cents"] = df_settled["pnl_cents"] / df_settled["contracts"]
    df_settled["session"] = df_settled["ts"].apply(_session_of)

    n_settled_markets = df_settled["market_ticker"].nunique()
    maker_rate = df_settled["is_maker"].mean()
    print("\n## headline")
    print(f"  settled fills:        {len(df_settled)}")
    print(f"  settled markets:      {n_settled_markets}")
    print(f"  maker fill rate:      {maker_rate:.2%}")

    # overall per-contract PnL (matches v12 backtest unit)
    overall = _stats("overall", df_settled["pnl_per_contract_cents"].to_numpy())
    print("\n## per-contract PnL (cents)  <- backtest target: +2.450")
    _print_table("by side", [
        overall,
        _stats("yes",
               df_settled[df_settled["side"] == "yes"]["pnl_per_contract_cents"].to_numpy()),
        _stats("no",
               df_settled[df_settled["side"] == "no"]["pnl_per_contract_cents"].to_numpy()),
    ])
    _print_table("by is_maker", [
        _stats("maker (1)",
               df_settled[df_settled["is_maker"] == 1]["pnl_per_contract_cents"].to_numpy()),
        _stats("taker (0)",
               df_settled[df_settled["is_maker"] == 0]["pnl_per_contract_cents"].to_numpy()),
    ])
    _print_table("by UTC session", [
        _stats(s,
               df_settled[df_settled["session"] == s]["pnl_per_contract_cents"].to_numpy())
        for s in ("asia", "eu", "us")
    ])

    # --- session x is_maker cross-tab ---
    # Diagnostic for "is session weakness an execution problem or a strategy
    # problem?" If maker mean is positive across all sessions but only taker
    # mean is bad in a given session, that session's underperformance is
    # execution (fixable via maker-only execution). If maker mean itself is
    # negative in a session, the strategy has true session dependence.
    cross_rows: list[GroupStats] = []
    for s in ("asia", "eu", "us"):
        for is_mk_val, is_mk_label in ((1, "maker"), (0, "taker")):
            mask = (df_settled["session"] == s) & (df_settled["is_maker"] == is_mk_val)
            sub = df_settled[mask]["pnl_per_contract_cents"].to_numpy()
            if len(sub) > 0:
                cross_rows.append(_stats(f"{s}-{is_mk_label}", sub))
    if cross_rows:
        _print_table("by session x is_maker", cross_rows)

    # --- verdict under the pre-set decision rule ---
    print("\n## verdict (pre-set decision rule)")
    n_markets_eval = n_settled_markets
    n_fills_eval = len(df_settled)
    evaluable = (
        n_markets_eval >= 50
        and n_fills_eval >= 30
        and maker_rate >= 0.50
    )
    if not evaluable:
        reasons = []
        if n_markets_eval < 50:
            reasons.append(f"only {n_markets_eval}/50 markets")
        if n_fills_eval < 30:
            reasons.append(f"only {n_fills_eval}/30 fills")
        if maker_rate < 0.50:
            reasons.append(f"maker rate {maker_rate:.2%} < 50%")
        print(f"  NOT EVALUABLE: {'; '.join(reasons)}. Keep collecting data.")
        return

    target = 2.45
    lo, hi = overall.lo, overall.hi
    if lo <= target <= hi:
        verdict = "EDGE INTACT (CI includes +2.45c)"
    elif hi >= 0 and target > hi:
        verdict = "DEGRADED BUT PLAUSIBLE (CI excludes +2.45c but includes 0)"
    elif hi < 0:
        verdict = "BACKTEST-LIVE GAP - HALT (CI entirely below 0)"
    else:
        verdict = "WORKING, SMALLER EDGE (CI > 0 but excludes +2.45c)"
    print(f"  {verdict}")
    print(f"  overall mean = {overall.mean:+.3f}c  95% CI = [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
