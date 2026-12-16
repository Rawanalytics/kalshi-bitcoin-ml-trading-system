"""Refit Platt calibrator on RECENT PAPER-TRADE data.

The existing fit_v12_calibrator.py refits on training fold caches - it's
deterministic on the original training distribution and would reproduce the
same A=7.5905 B=-3.8118 coefficients we already have.

This script fits a new calibrator using paper-trade fills that have actually
been made by the live engine. The workflow:
  1. Pull fills.reason from paper_trade.sqlite (contains the calibrated
     pred_p_no for each emitted intent).
  2. Inverse-Platt with the CURRENT calibrator's (A, B) to recover the raw
     model output for each fill (the pre-calibration raw_p_no).
  3. Look up actual outcomes (yes_won) from candle parquets - the same source
     v12_model.py uses for settlement_bias_50.
  4. Fit a new PlattCalibrator on (raw_p_no, label_no_wins) pairs reflecting
     the CURRENT regime's pricing-vs-outcome relationship.
  5. Save to data/v12_calibrator_refit.pkl (NOT overwriting the current one;
     swap is a separate, deliberate step).

The output is diagnostic: it prints both calibrators side-by-side, calibration
buckets pre/post, and a directional prediction of whether the new calibrator
would push pred_p_no higher (more NO bets) or lower (more YES bets) than the
current one. Use that to decide whether to deploy.

CAVEATS:
  - Fills represent a SELECTED subset of model evaluations (only signals that
    fired). Calibrating on this distribution is what matters for the live
    strategy's emit rate, but it's not the same as fitting on the unconditional
    raw-output distribution. This is fine for our purpose - we want the
    calibrator that produces correct outcome probabilities FOR THE TRADES THE
    STRATEGY ACTUALLY EMITS.
  - Multiple fills per market share the same outcome (label overlap). Original
    training calibration didn't apply sample weighting either, so we match that
    for consistency.
  - Inverse Platt clips pred to (eps, 1-eps) to avoid log(0). Edge cases are
    rare in fill data but worth flagging if min/max are at the clip boundary.

USAGE (inside the v12-engine container, on the droplet):
    python -m scripts.fit_v12_calibrator_paper                          # all fills
    python -m scripts.fit_v12_calibrator_paper --since 2026-05-27T07:42:30Z  # Phase 1d-only
    python -m scripts.fit_v12_calibrator_paper --since 2026-05-21T22:00:38Z  # Phase 1b+1c+1d combined

The phase start times are in scripts/eval_phase1d_combined.py.

Expected runtime: 10-30 seconds (mostly parquet scan for outcomes).
"""
from __future__ import annotations

import argparse
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.models.calibrator import PlattCalibrator

ET = ZoneInfo("America/New_York")


def parse_close_ts(ticker: str) -> pd.Timestamp | None:
    """KXBTC15M-26MAY270700-00 -> close UTC timestamp."""
    try:
        body = ticker.split("-")[1]
        yy = "20" + body[:2]
        mmm = body[2:5]
        dd = body[5:7]
        hh = body[7:9]
        mm = body[9:11]
        et_dt = datetime.strptime(f"{yy}{mmm}{dd}{hh}{mm}", "%Y%b%d%H%M")
        return pd.Timestamp(et_dt.replace(tzinfo=ET)).tz_convert("UTC")
    except Exception:
        return None


def load_outcomes_from_candles(candles_dir: Path, tickers: set) -> dict:
    """Read candle parquets, return {ticker: yes_won} for matched tickers."""
    out: dict[str, bool] = {}
    files = sorted(candles_dir.glob("*/*.parquet"))
    for f in files:
        ticker = f.stem
        if ticker not in tickers:
            continue
        try:
            df = pd.read_parquet(f)
            if df.empty:
                continue
            last = df.iloc[-1]
            yes_close = last.get("yes_close")
            if pd.isna(yes_close):
                yes_close = last.get("yes_bid_close") or last.get("yes_ask_close")
            if pd.isna(yes_close):
                continue
            out[ticker] = bool(float(yes_close) >= 50.0)
        except Exception:
            continue
    return out


def inverse_platt(pred: np.ndarray, A: float, B: float, eps: float = 1e-6) -> np.ndarray:
    """Inverse of sigmoid(A*raw + B) = pred  ->  raw = (logit(pred) - B) / A."""
    pred_clipped = np.clip(pred, eps, 1.0 - eps)
    logit = np.log(pred_clipped / (1.0 - pred_clipped))
    return (logit - B) / A


def normalize_since(since: str) -> str:
    """Strip timezone suffix so SQL string-compare works lexicographically against
    fills.ts values like '2026-05-27T07:45:37.495278+00:00'."""
    return since.rstrip("Z").split("+")[0].strip()


def main(
    db_path: Path,
    candles_dir: Path,
    current_cal_path: Path,
    out_path: Path,
    since: str | None,
    strategy: str,
) -> None:
    now_iso = pd.Timestamp.now(tz="UTC").isoformat()
    print(f"# fit_v12_calibrator_paper - {now_iso}")
    print(f"  db:       {db_path}")
    print(f"  candles:  {candles_dir}")
    print(f"  current:  {current_cal_path}")
    print(f"  out:      {out_path}")
    print(f"  since:    {since or '(all data)'}")
    print(f"  strategy: {strategy}")
    print()

    # ---- Load current calibrator (for inverse Platt) ----
    current = PlattCalibrator.load(current_cal_path)
    print(f"Current calibrator: A={current.A:+.4f}  B={current.B:+.4f}  n_train={current.n_train}")
    if current.metadata:
        m = current.metadata
        print(f"  metadata: raw_mean={m.get('raw_mean', float('nan')):.4f}  "
              f"cal_mean={m.get('calibrated_mean', float('nan')):.4f}  "
              f"actual_mean={m.get('actual_mean', float('nan')):.4f}")
    print()

    # ---- Pull fills ----
    con = sqlite3.connect(str(db_path))
    if since:
        since_norm = normalize_since(since)
        rows = con.execute(
            "SELECT ts, market_ticker, side, reason FROM fills "
            "WHERE strategy=? AND ts >= ? ORDER BY ts",
            (strategy, since_norm),
        ).fetchall()
    else:
        rows = con.execute(
            "SELECT ts, market_ticker, side, reason FROM fills "
            "WHERE strategy=? ORDER BY ts",
            (strategy,),
        ).fetchall()
    print(f"Pulled {len(rows):,} fills from db")

    # ---- Parse pred_p_no ----
    pat = re.compile(r"pred_p_no=([\d.]+)")
    parsed: list[tuple] = []
    for ts, ticker, side, reason in rows:
        m = pat.search(reason or "")
        if not m:
            continue
        pred = float(m.group(1))
        if not (0.0 < pred < 1.0):
            continue
        parsed.append((ts, ticker, side, pred))
    print(f"Parsed pred_p_no from {len(parsed):,} fills")

    if not parsed:
        print("No usable fills. Exiting.")
        return

    df = pd.DataFrame(parsed, columns=["ts", "market_ticker", "side", "pred_p_no"])

    # ---- Look up outcomes ----
    print("Loading outcomes from candle parquets...")
    tickers = set(df["market_ticker"].unique())
    outcomes = load_outcomes_from_candles(candles_dir, tickers)
    print(f"  resolved {len(outcomes):,}/{len(tickers):,} unique tickers")

    df["yes_won"] = df["market_ticker"].map(outcomes)
    before_drop = len(df)
    df = df.dropna(subset=["yes_won"]).copy()
    print(f"  after outcome join: {len(df):,}/{before_drop:,} fills retained")

    if len(df) < 100:
        print(f"WARNING: only {len(df)} fills with outcomes. Refit will be unreliable.")
        if len(df) < 30:
            print("ABORTING: too few samples for a Platt fit.")
            return

    df["label_no_wins"] = (~df["yes_won"].astype(bool)).astype(int)

    # ---- Inverse current Platt to recover raw_p_no ----
    df["raw_p_no"] = inverse_platt(df["pred_p_no"].to_numpy(), current.A, current.B)

    print(f"\nFill distribution (n={len(df):,}):")
    print(f"  pred_p_no (current cal applied): mean={df['pred_p_no'].mean():.4f} "
          f"median={df['pred_p_no'].median():.4f} "
          f"range=[{df['pred_p_no'].min():.4f}, {df['pred_p_no'].max():.4f}]")
    print(f"  raw_p_no  (inverse of current):  mean={df['raw_p_no'].mean():.4f} "
          f"median={df['raw_p_no'].median():.4f} "
          f"range=[{df['raw_p_no'].min():.4f}, {df['raw_p_no'].max():.4f}]")
    print(f"  label_no_wins (actual NO rate):  mean={df['label_no_wins'].mean():.4f}")

    gap_pred = float(df["pred_p_no"].mean() - df["label_no_wins"].mean())
    gap_raw = float(df["raw_p_no"].mean() - df["label_no_wins"].mean())
    print(f"\nPre-refit gap (predicted - actual):")
    print(f"  current calibrated pred mean vs actual: {gap_pred:+.4f}  "
          f"({'under' if gap_pred < 0 else 'over'}-predicts NO by {abs(gap_pred)*100:.1f}pp)")
    print(f"  raw model output vs actual:             {gap_raw:+.4f}")

    # ---- Fit new Platt ----
    print("\nFitting new Platt sigmoid calibrator on (raw_p_no, label_no_wins)...")
    cal = PlattCalibrator()
    cal.fit(df["raw_p_no"].to_numpy(), df["label_no_wins"].to_numpy())
    print(f"  {cal}")

    # ---- Side-by-side comparison ----
    print(f"\n=== CALIBRATOR COMPARISON ===")
    print(f"  Current: A={current.A:+.4f}  B={current.B:+.4f}")
    print(f"  New:     A={cal.A:+.4f}  B={cal.B:+.4f}")
    print(f"  delta A:     {cal.A - current.A:+.4f}")
    print(f"  delta B:     {cal.B - current.B:+.4f}")

    # ---- Calibration buckets ----
    print(f"\n=== CALIBRATION BUCKETS BY RAW p_no ===")
    print(f"  {'raw range':<14} {'n':>6} {'raw mean':>9} {'cur cal':>9} {'new cal':>9} "
          f"{'actual':>8} {'cur gap':>9} {'new gap':>9}")
    cur_probs = current.transform(df["raw_p_no"].to_numpy())
    new_probs = cal.transform(df["raw_p_no"].to_numpy())
    raw_arr = df["raw_p_no"].to_numpy()
    y_arr = df["label_no_wins"].to_numpy()
    bins = np.linspace(0.0, 1.0, 11)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (raw_arr >= lo) & ((raw_arr < hi) if hi < 1.0 else (raw_arr <= hi))
        n = int(mask.sum())
        if n == 0:
            continue
        raw_m = float(raw_arr[mask].mean())
        cur_m = float(cur_probs[mask].mean())
        new_m = float(new_probs[mask].mean())
        act_m = float(y_arr[mask].mean())
        print(f"  [{lo:.2f}, {hi:.2f}) {n:>6,} "
              f"{raw_m:>9.4f} {cur_m:>9.4f} {new_m:>9.4f} "
              f"{act_m:>8.4f} {cur_m - act_m:>+9.4f} {new_m - act_m:>+9.4f}")

    # ---- Impact preview ----
    print(f"\n=== IMPACT PREVIEW ===")
    cur_pred_mean = float(cur_probs.mean())
    new_pred_mean = float(new_probs.mean())
    print(f"  current calibrator -> pred_p_no mean across fills: {cur_pred_mean:.4f}")
    print(f"  new     calibrator -> pred_p_no mean across fills: {new_pred_mean:.4f}")
    delta = new_pred_mean - cur_pred_mean
    if delta > 0.005:
        print(f"  -> NEW pushes pred_p_no HIGHER by {delta*100:.1f}pp")
        print(f"  -> Expect MORE NO bets, FEWER YES bets (directionally fixes the collapse)")
    elif delta < -0.005:
        print(f"  -> NEW pushes pred_p_no LOWER by {-delta*100:.1f}pp")
        print(f"  -> Expect FEWER NO bets, MORE YES bets (would NOT fix the NO collapse)")
    else:
        print(f"  -> NEW and current produce nearly identical predictions (delta < 0.5pp)")
        print(f"  -> Refit suggests calibrator is NOT the cause of degradation")

    # ---- Save ----
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cal.save(out_path)
    sz = out_path.stat().st_size / 1024.0
    print(f"\nSaved new calibrator to {out_path}  ({sz:.1f} KB)")
    print()
    print("To deploy on the server:")
    print(f"  # 1. Backup current calibrator:")
    print(f"  cp data/v12_calibrator.pkl data/v12_calibrator.PRE_REFIT_$(date +%Y%m%d).pkl")
    print(f"  # 2. Swap in the new calibrator:")
    print(f"  cp {out_path.name} data/v12_calibrator.pkl")
    print(f"  # 3. Restart engine to pick up new calibrator:")
    print(f"  docker compose up -d --build")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=Path("/app/data/paper_trade.sqlite"),
                    help="Path to paper_trade.sqlite (in-container default /app/data/...).")
    ap.add_argument("--candles", type=Path, default=Path("/app/data/kalshi/candles"),
                    help="Path to candle parquets directory.")
    ap.add_argument("--current", type=Path, default=Path("/app/data/v12_calibrator.pkl"),
                    help="Path to current Platt calibrator pickle.")
    ap.add_argument("--out", type=Path, default=Path("/app/data/v12_calibrator_refit.pkl"),
                    help="Output path for the new calibrator (default: v12_calibrator_refit.pkl).")
    ap.add_argument("--since", type=str, default=None,
                    help="Optional ISO timestamp; only fit on fills at or after this time. "
                         "Recommend '2026-05-27T07:42:30Z' for Phase 1d-only.")
    ap.add_argument("--strategy", type=str, default="v12_model",
                    help="Strategy name to filter fills (default: v12_model).")
    args = ap.parse_args()
    main(args.db, args.candles, args.current, args.out, args.since, args.strategy)
