"""Unified P&L eval for the Phase 1d hybrid configuration.

Phase 1d is a session-aware hybrid:
  - us session (UTC 14-23): limit-at-bid execution  (Phase 1b mode)
  - eu session (UTC 7-13):  forced taker execution  (Phase 1c mode)
  - asia session:           DROPPED from --sessions

Because each session in Phase 1d inherits its execution mode from a prior
phase, this eval treats the Phase 1d hybrid as a single configuration and
shows ONE consolidated P&L table over all fills that match the Phase 1d
execution scheme.

Included fills:
  - us-session fills from Phase 1b (limit-at-bid era)  +  Phase 1d
  - eu-session fills from Phase 1c (forced-taker era)  +  Phase 1d

Excluded fills:
  - all asia fills (no longer trading)
  - Phase 1c us fills (wrong execution mode for us)
  - Phase 1b eu fills (wrong execution mode for eu)

The result is "what is the P&L of the Phase 1d hybrid configuration,
backfilled with same-execution-mode data?"

Usage (inside the v12-engine container):

    python -m scripts.eval_phase1d_combined --db /app/data/paper_trade.sqlite

From the droplet host (one-shot via docker compose):

    docker compose exec -T v12-engine python -m scripts.eval_phase1d_combined \
        --db /app/data/paper_trade.sqlite
"""

from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# Reuse the helpers already battle-tested in the main eval. This keeps PnL
# semantics, settlement loading, bootstrap CI, and session bucketing identical
# to what `python -m scripts.eval_paper_trade` reports - so combined-baseline
# numbers are directly comparable to historical readings in the project docs.
from scripts.eval_paper_trade import (
    GroupStats,
    _bootstrap_ci,
    _load_settlements,
    _per_fill_pnl_cents,
    _print_table,
    _session_of,
    _stats,
)

# ---------- Phase boundaries (UTC) ----------------------------------------
# Timestamps as logged at each deploy.
PHASE_1B_START = "2026-05-21T22:00:38+00:00"
PHASE_1C_START = "2026-05-25T08:26:27+00:00"   # also = Phase 1b end
PHASE_1D_START = "2026-05-27T07:42:30+00:00"   # also = Phase 1c end


# ---------- data loading --------------------------------------------------


def _read_fills(db: Path, since: str, strategy: str | None = "v12_model") -> pd.DataFrame:
    """Read fills from SQLite since `since`, filtered to one strategy."""
    conn = sqlite3.connect(str(db))
    where = ["ts >= ?"]
    params: list = [since]
    if strategy:
        where.append("strategy = ?")
        params.append(strategy)
    sql = "SELECT * FROM fills WHERE " + " AND ".join(where)
    df = pd.read_sql_query(sql, conn, params=params)
    conn.close()
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["session"] = df["ts"].apply(_session_of)
    return df


def _annotate_pnl(df: pd.DataFrame, candles_root: Path) -> pd.DataFrame:
    """Attach settlements + per-contract PnL to a fills DataFrame.

    Drops fills in markets that haven't settled (or that we can't resolve).
    """
    if df.empty:
        return df
    markets = df["market_ticker"].unique().tolist()
    settlements = _load_settlements(markets, candles_root)
    df = df[df["market_ticker"].isin(settlements)].copy()
    if df.empty:
        return df
    df["yes_won"] = df["market_ticker"].map(settlements)
    df["pnl_cents"] = df.apply(
        lambda r: _per_fill_pnl_cents(r, bool(r["yes_won"])), axis=1
    )
    df["pnl_per_contract_cents"] = df["pnl_cents"] / df["contracts"]
    return df


# ---------- the Phase 1d hybrid filter ------------------------------------


def _filter_phase1d_hybrid(df: pd.DataFrame) -> pd.DataFrame:
    """All fills matching the Phase 1d execution scheme, across phases.

    us-session fills must be from a limit-at-bid era (Phase 1b or Phase 1d).
    eu-session fills must be from a forced-taker era  (Phase 1c or Phase 1d).
    asia-session fills are excluded entirely.
    """
    in_phase_1b = (df["ts"] >= PHASE_1B_START) & (df["ts"] < PHASE_1C_START)
    in_phase_1c = (df["ts"] >= PHASE_1C_START) & (df["ts"] < PHASE_1D_START)
    in_phase_1d = df["ts"] >= PHASE_1D_START

    us_keep = (df["session"] == "us") & (in_phase_1b | in_phase_1d)
    eu_keep = (df["session"] == "eu") & (in_phase_1c | in_phase_1d)

    return df[us_keep | eu_keep].copy()


# ---------- main ----------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=Path("data/paper_trade.sqlite"))
    ap.add_argument("--candles", type=Path, default=Path("data/kalshi/candles"))
    args = ap.parse_args()

    if not args.db.exists():
        print(f"[err] {args.db} not found - no fills yet.")
        return

    print(f"# eval_phase1d_combined - {datetime.now(timezone.utc).isoformat()}")
    print(f"  db:               {args.db}")
    print(f"  Phase boundaries (UTC):")
    print(f"    Phase 1b start: {PHASE_1B_START}")
    print(f"    Phase 1c start: {PHASE_1C_START}  (= Phase 1b end)")
    print(f"    Phase 1d start: {PHASE_1D_START}  (= Phase 1c end)")
    print(f"  Inclusion rule:   us fills from (1b + 1d), eu fills from (1c + 1d).")
    print(f"                    Asia excluded. Phase 1c us + Phase 1b eu excluded.")

    df = _read_fills(args.db, since=PHASE_1B_START)
    if df.empty:
        print("[warn] no fills since Phase 1b start.")
        return

    df = _annotate_pnl(df, args.candles)
    if df.empty:
        print("[warn] no settled fills since Phase 1b start.")
        return

    hybrid = _filter_phase1d_hybrid(df)
    if hybrid.empty:
        print("[warn] no settled fills match the Phase 1d hybrid scheme yet.")
        return

    # ---- window summary ----
    print(f"\n{'=' * 72}")
    print(f"# PHASE 1d HYBRID P&L  (us limit-at-bid + eu forced-taker)")
    print(f"{'=' * 72}")
    print(f"  fills:          {len(hybrid)}")
    print(f"  markets:        {hybrid['market_ticker'].nunique()}")
    print(f"  range:          {hybrid['ts'].min().isoformat()}  ->  {hybrid['ts'].max().isoformat()}")
    print(f"  maker rate:     {hybrid['is_maker'].mean():.2%}")
    n_us = int((hybrid["session"] == "us").sum())
    n_eu = int((hybrid["session"] == "eu").sum())
    print(f"  us fills:       {n_us}  (Phase 1b us + Phase 1d us, both limit-at-bid)")
    print(f"  eu fills:       {n_eu}  (Phase 1c eu + Phase 1d eu, both forced-taker)")

    # ---- one P&L table with all the breakdowns ----
    overall = _stats("overall", hybrid["pnl_per_contract_cents"].to_numpy())
    _print_table("per-contract PnL (cents)", [overall])

    _print_table("by UTC session", [
        _stats("us",
               hybrid[hybrid["session"] == "us"]["pnl_per_contract_cents"].to_numpy()),
        _stats("eu",
               hybrid[hybrid["session"] == "eu"]["pnl_per_contract_cents"].to_numpy()),
    ])

    _print_table("by is_maker", [
        _stats("maker (1)",
               hybrid[hybrid["is_maker"] == 1]["pnl_per_contract_cents"].to_numpy()),
        _stats("taker (0)",
               hybrid[hybrid["is_maker"] == 0]["pnl_per_contract_cents"].to_numpy()),
    ])

    cross_rows: list[GroupStats] = []
    for s in ("us", "eu"):
        for is_mk_val, is_mk_label in ((0, "taker"), (1, "maker")):
            mask = (hybrid["session"] == s) & (hybrid["is_maker"] == is_mk_val)
            sub = hybrid[mask]["pnl_per_contract_cents"].to_numpy()
            if len(sub) > 0:
                cross_rows.append(_stats(f"{s}-{is_mk_label}", sub))
    if cross_rows:
        _print_table("by session x is_maker", cross_rows)

    _print_table("by side", [
        _stats("yes",
               hybrid[hybrid["side"] == "yes"]["pnl_per_contract_cents"].to_numpy()),
        _stats("no",
               hybrid[hybrid["side"] == "no"]["pnl_per_contract_cents"].to_numpy()),
    ])

    # ---- decision-rule readout ----
    us_taker = hybrid[(hybrid["session"] == "us") & (hybrid["is_maker"] == 0)][
        "pnl_per_contract_cents"
    ].to_numpy()
    us_taker_stats = _stats("us-taker", us_taker)
    us_overall = hybrid[hybrid["session"] == "us"]["pnl_per_contract_cents"].to_numpy()
    us_overall_stats = _stats("us-overall", us_overall)

    print(f"\n## Live decision metrics  (us session is the deploy target)")
    print(f"  us-overall:  mean {us_overall_stats.mean:+.3f}c  CI [{us_overall_stats.lo:+.3f}, {us_overall_stats.hi:+.3f}]  n={us_overall_stats.n}")
    print(f"  us-taker:    mean {us_taker_stats.mean:+.3f}c  CI [{us_taker_stats.lo:+.3f}, {us_taker_stats.hi:+.3f}]  n={us_taker_stats.n}")
    print(f"  Locked Phase 1b reference: us-taker +12.61c CI [+8.22, +16.95] at n=371")
    print(f"  Live gate: us-overall CI lo > 0  AND  us-overall mean >= +5c")
    gate_lo_positive = us_overall_stats.lo > 0
    gate_mean_threshold = us_overall_stats.mean >= 5.0
    print(f"    us-overall CI lo > 0:    {'PASS' if gate_lo_positive else 'FAIL'}  (lo={us_overall_stats.lo:+.3f})")
    print(f"    us-overall mean >= +5c:  {'PASS' if gate_mean_threshold else 'FAIL'}  (mean={us_overall_stats.mean:+.3f})")
    if gate_lo_positive and gate_mean_threshold:
        print(f"  -> GATE OPEN. Deploy us-only limit-at-bid with real money when funds clear.")
    else:
        print(f"  -> GATE NOT YET OPEN. Continue accumulating Phase 1d us data.")


if __name__ == "__main__":
    main()
