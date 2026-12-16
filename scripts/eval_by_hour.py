"""Evaluate paper-trade PnL bucketed by UTC hour-of-day.

Joins fills with the settlements table to compute per-fill realized PnL,
then groups by hour to surface intra-session edge patterns.

Uses the same per-fill PnL formula as scripts/eval_paper_trade.py:
    BUY YES at price p: paid p+fee, payoff = 100 if yes_won else 0
    BUY NO  at price p: paid p+fee, payoff = 100 if NOT yes_won else 0

Run inside the engine container:
    docker compose exec -T v12-engine python -m scripts.eval_by_hour
or with options:
    docker compose exec -T v12-engine python -m scripts.eval_by_hour --since 2026-05-25 --min-n 30
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def bootstrap_ci(x: np.ndarray, n_resamples: int = 5_000, alpha: float = 0.05) -> tuple[float, float, float]:
    """Return (mean, lo, hi) of percentile bootstrap CI on the mean of x."""
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(42)
    means = rng.choice(x, size=(n_resamples, len(x)), replace=True).mean(axis=1)
    return (
        float(np.mean(x)),
        float(np.percentile(means, 100 * alpha / 2)),
        float(np.percentile(means, 100 * (1 - alpha / 2))),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Per-hour PnL eval for v12 paper data.")
    parser.add_argument(
        "--db", default="/app/data/paper_trade.sqlite",
        help="Path to paper_trade.sqlite",
    )
    parser.add_argument(
        "--strategy", default="v12_model",
        help="Strategy name filter (default v12_model)",
    )
    parser.add_argument(
        "--since", default=None,
        help="ISO timestamp lower bound (e.g. 2026-05-25 or 2026-05-25T00:00:00Z)",
    )
    parser.add_argument(
        "--min-n", type=int, default=30,
        help="Flag hours with n_fills below this as low-sample (default 30)",
    )
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"ERROR: db not found at {db_path}", file=sys.stderr)
        return 1

    con = sqlite3.connect(str(db_path))

    # --- inspect settlements schema -----------------------------------------
    settle_cols = [r[1] for r in con.execute("PRAGMA table_info(settlements)").fetchall()]
    if not settle_cols:
        print("ERROR: no settlements table in db.", file=sys.stderr)
        return 1

    # Find the yes_won-equivalent column
    yes_won_col = None
    for cand in ("yes_won", "settled_yes", "settle_yes", "yes_settled", "outcome_yes"):
        if cand in settle_cols:
            yes_won_col = cand
            break
    # Or detect by data - settlements often have a boolean-ish column
    if yes_won_col is None:
        # Try to find a column that's binary
        for c in settle_cols:
            if c in ("market_ticker", "ts", "resolved_at", "created_at"):
                continue
            vals = con.execute(f"SELECT DISTINCT {c} FROM settlements LIMIT 5").fetchall()
            v = {r[0] for r in vals}
            if v <= {0, 1, True, False, None}:
                yes_won_col = c
                print(f"  (detected yes_won column heuristically: {c})", file=sys.stderr)
                break

    if yes_won_col is None:
        print(f"ERROR: cannot find yes_won column. settlements columns: {settle_cols}", file=sys.stderr)
        return 1

    # --- load fills ---------------------------------------------------------
    where = ["strategy = ?"]
    params: list = [args.strategy]
    if args.since:
        where.append("ts >= ?")
        params.append(args.since)
    where_clause = " AND ".join(where)

    fills_sql = f"""
        SELECT
            ts, market_ticker, side, action, contracts, price_cents, fee_cents
        FROM fills
        WHERE {where_clause}
    """
    fills = pd.read_sql(fills_sql, con, params=params)
    if fills.empty:
        print(f"No fills matched filter strategy={args.strategy} since={args.since}")
        return 0

    fills["ts"] = pd.to_datetime(fills["ts"], utc=True)

    # --- load settlements ---------------------------------------------------
    settlements = pd.read_sql(
        f"SELECT market_ticker, {yes_won_col} as yes_won FROM settlements",
        con,
    )
    settlements["yes_won"] = settlements["yes_won"].astype(bool)
    settle_map = dict(zip(settlements["market_ticker"], settlements["yes_won"]))

    # --- compute per-fill PnL -----------------------------------------------
    fills["yes_won"] = fills["market_ticker"].map(settle_map)
    settled_fills = fills.dropna(subset=["yes_won"]).copy()
    settled_fills["yes_won"] = settled_fills["yes_won"].astype(bool)

    print()
    print(f"db: {db_path}")
    print(f"strategy: {args.strategy}    since: {args.since or '(all)'}")
    print(f"total fills loaded:    {len(fills):>6,}")
    print(f"fills with settlement: {len(settled_fills):>6,}")
    print(f"settled coverage:      {len(settled_fills) / len(fills) * 100:>5.1f}%")
    print()

    if settled_fills.empty:
        print("No settled fills to evaluate. Try --since with a later date.")
        return 0

    # Per-contract realized PnL formula matches eval_paper_trade.py:
    #   payoff = 100 if won_my_side else 0
    #   pnl_per_contract = payoff - price - fee
    won_my_side = (
        ((settled_fills["side"] == "yes") & settled_fills["yes_won"])
        | ((settled_fills["side"] == "no") & ~settled_fills["yes_won"])
    )
    settled_fills["payoff_c"] = won_my_side.astype(float) * 100.0
    settled_fills["pnl_per_contract_c"] = (
        settled_fills["payoff_c"] - settled_fills["price_cents"] - settled_fills["fee_cents"]
    )
    settled_fills["total_pnl_c"] = settled_fills["pnl_per_contract_c"] * settled_fills["contracts"]
    settled_fills["hour_utc"] = settled_fills["ts"].dt.hour

    # --- overall stats -------------------------------------------------------
    mean_overall, lo_overall, hi_overall = bootstrap_ci(settled_fills["pnl_per_contract_c"].values)
    print(f"OVERALL: mean=+{mean_overall:.2f}c/contract  "
          f"95% CI [{lo_overall:+.2f}, {hi_overall:+.2f}]  "
          f"n={len(settled_fills):,}  "
          f"total realized PnL ${settled_fills['total_pnl_c'].sum()/100:+.2f}")
    print()

    # --- per-hour breakdown --------------------------------------------------
    print(f"{'hour':>5} {'n':>6} {'mean_c':>8} {'CI_lo':>8} {'CI_hi':>8} "
          f"{'total$':>9} {'YES%':>5} {'maker?':>6} {'verdict'}")
    print("-" * 92)

    for hour, gdf in settled_fills.groupby("hour_utc"):
        n = len(gdf)
        if n == 0:
            continue
        pnl_arr = gdf["pnl_per_contract_c"].values
        mean, lo, hi = bootstrap_ci(pnl_arr)
        total = gdf["total_pnl_c"].sum() / 100.0
        pct_yes = (gdf["side"] == "yes").mean() * 100.0

        # Verdict
        if n < args.min_n:
            verdict = f"LOW-N (n<{args.min_n})"
        elif lo > 0:
            verdict = "STRONG  (CI > 0)"
        elif hi < 0:
            verdict = "AVOID   (CI < 0)"
        elif mean > 0:
            verdict = "ok"
        else:
            verdict = "weak"

        print(f"  {hour:>2}h {n:>6,} {mean:>+7.2f}c {lo:>+7.2f}c {hi:>+7.2f}c "
              f"{total:>+8.2f}$ {pct_yes:>4.0f}% {'      ':>6} {verdict}")

    print()
    print("Note: 'verdict' uses 95% bootstrap CI. STRONG = CI lower bound > 0 (statistical-significance positive).")
    print(f"      Hours with n < {args.min_n} flagged LOW-N - interpret cautiously.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
