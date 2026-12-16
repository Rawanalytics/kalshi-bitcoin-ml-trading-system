"""Diagnose v12 model calibration on archived paper-trade data.

The question this script answers: **does v12's pred_p_no actually predict
NO-winning outcomes in the data we ran in paper trade?**

Why we care: we discovered that the helper passes `p_model = pred_p_no` (=
P(NO)) into `fractional_kelly`, but the helper's math expects `p_model =
P(YES)`. That's a sign error - and yet the maker subset showed positive PnL
across multiple evals. Three possibilities:

  (1) The model is badly miscalibrated AND the inversion accidentally produces
      correct bets - "two wrongs make a right." Fixing the sign would break it.
  (2) The model has real signal but anti-predictive: high pred_p_no means
      low actual P(NO). Strange but possible if training labels were inverted
      somewhere we haven't found.
  (3) The "edge" we measured was noise / fee-mechanics artifact - there's no
      real predictive content in pred_p_no at all.

This script picks between (1), (2), and (3) by computing:

  - Calibration buckets: when model says pred_p_no = X, what was the actual
    rate of NO winning?
  - Pearson correlation (pred_p_no vs is_no_won)
  - "AUC" - for binary outcome, the probability that a random NO-winning
    sample has higher pred than a random YES-winning sample
  - Sign-direction test: when pred_p_no < 0.5, does NO actually win more or
    less often than 50%?

Usage:
    .venv/bin/python -m scripts.diagnose_predictions
    .venv/bin/python -m scripts.diagnose_predictions --db data/paper_trade.PRE_BUG2_ACTIVATION.sqlite
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd


KALSHI_PROD_BASE = "https://api.elections.kalshi.com/trade-api/v2"
ET = ZoneInfo("America/New_York")


# ----- settlement lookup (copied from eval_paper_trade for self-contained use) -----


def _parse_close_ts(ticker: str) -> datetime | None:
    try:
        body = ticker.split("-")[1]
        yy = "20" + body[:2]
        mmm = body[2:5]
        dd = body[5:7]
        hh = body[7:9]
        mm = body[9:11]
        et_dt = datetime.strptime(f"{yy}{mmm}{dd}{hh}{mm}", "%Y%b%d%H%M")
        return et_dt.replace(tzinfo=ET).astimezone(timezone.utc)
    except Exception:
        return None


def _yes_won_from_parquet(path: Path) -> bool | None:
    try:
        df = pd.read_parquet(path)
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


def _fetch_yes_won(ticker: str, client: httpx.Client) -> bool | None:
    close_ts = _parse_close_ts(ticker)
    if close_ts is None:
        return None
    start_ts = int(close_ts.timestamp()) - 16 * 60
    end_ts = int(close_ts.timestamp()) + 60
    url = f"{KALSHI_PROD_BASE}/series/KXBTC15M/markets/{ticker}/candlesticks"
    for attempt in range(2):
        try:
            resp = client.get(url, params={"start_ts": start_ts, "end_ts": end_ts, "period_interval": 1}, timeout=10.0)
        except Exception:
            return None
        if resp.status_code == 429 and attempt == 0:
            time.sleep(5)
            continue
        break
    if resp.status_code != 200:
        return None
    try:
        candles = resp.json().get("candlesticks", []) or []
    except Exception:
        return None
    for c in reversed(candles):
        price = c.get("price") or {}
        close_str = price.get("close_dollars") or price.get("previous_dollars")
        if close_str is None:
            continue
        try:
            return bool(int(round(float(close_str) * 100)) >= 50)
        except (ValueError, TypeError):
            continue
    return None


def load_settlements(tickers: list[str], candles_root: Path) -> dict[str, bool]:
    by_stem: dict[str, Path] = {}
    if candles_root.is_dir():
        by_stem = {p.stem: p for p in candles_root.glob("*/*.parquet")}
    out: dict[str, bool] = {}
    missing: list[str] = []
    for t in tickers:
        p = by_stem.get(t)
        if p is None:
            missing.append(t)
            continue
        won = _yes_won_from_parquet(p)
        if won is not None:
            out[t] = won
        else:
            missing.append(t)
    if missing:
        print(f"  fetching {len(missing)} from API...")
        n = 0
        with httpx.Client() as client:
            for t in missing:
                won = _fetch_yes_won(t, client)
                if won is not None:
                    out[t] = won
                    n += 1
        print(f"  API resolved {n} of {len(missing)}")
    return out


# ----- parsing pred from the reason field -----

_PRED_RE = re.compile(r"pred=([0-9.]+)")


def parse_pred(reason: str | None) -> float | None:
    if not reason:
        return None
    m = _PRED_RE.search(reason)
    if not m:
        return None
    try:
        return float(m.group(1))
    except (ValueError, TypeError):
        return None


# ----- analytics -----


def calibration_buckets(pred: np.ndarray, actual_no_won: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Bin pred values and report actual NO-win rate within each bin."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        # include hi=1.0 in the last bin
        if hi >= 1.0:
            mask = (pred >= lo) & (pred <= hi)
        else:
            mask = (pred >= lo) & (pred < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        out.append({
            "pred_lo": float(lo),
            "pred_hi": float(hi),
            "n": n,
            "mean_pred": float(pred[mask].mean()),
            "actual_no_rate": float(actual_no_won[mask].mean()),
        })
    return out


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def auc_binary(pred: np.ndarray, actual_no_won: np.ndarray) -> float:
    """Mann-Whitney-Wilcoxon AUC for binary outcomes.

    P(random NO-winning sample has higher pred than random YES-winning sample).
    0.5 = no discrimination. >0.5 = pred_p_no positively predicts NO. <0.5 =
    pred_p_no anti-predicts (higher pred -> less likely NO won).
    """
    pos = pred[actual_no_won == 1]
    neg = pred[actual_no_won == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # AUC via rank-sum
    n_pos = len(pos)
    n_neg = len(neg)
    combined = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
    order = np.argsort(combined)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(combined) + 1)
    # Handle ties by averaging ranks for tied groups
    df = pd.DataFrame({"v": combined, "r": ranks})
    df["avg_rank"] = df.groupby("v")["r"].transform("mean")
    rank_sum_pos = df["avg_rank"].to_numpy()[labels == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def brier_score(pred: np.ndarray, actual_no_won: np.ndarray) -> float:
    return float(np.mean((pred - actual_no_won) ** 2))


# ----- main -----


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=Path("data/paper_trade.PRE_BUG2_ACTIVATION.sqlite"))
    ap.add_argument("--candles", type=Path, default=Path("data/kalshi/candles"))
    args = ap.parse_args()

    if not args.db.exists():
        print(f"[err] {args.db} not found.")
        return

    print(f"# diagnose_predictions - {datetime.now(timezone.utc).isoformat()}")
    print(f"  db: {args.db}")

    conn = sqlite3.connect(str(args.db))
    df = pd.read_sql_query(
        "SELECT ts, market_ticker, side, contracts, price_cents, fee_cents, is_maker, reason FROM fills",
        conn,
    )
    conn.close()

    if df.empty:
        print("[err] no fills.")
        return

    print(f"  fills: {len(df)}, markets: {df['market_ticker'].nunique()}")

    # Parse pred from reason
    df["pred_p_no"] = df["reason"].apply(parse_pred)
    n_parsed = df["pred_p_no"].notna().sum()
    print(f"  pred parsed: {n_parsed} of {len(df)}")
    if n_parsed == 0:
        print("[err] no pred values parsed.")
        return

    # Get settlements
    print("\n## loading settlements")
    markets = df["market_ticker"].unique().tolist()
    settlements = load_settlements(markets, args.candles)
    print(f"  settled: {len(settlements)} of {len(markets)}")

    if not settlements:
        print("[err] no settlements available.")
        return

    df["yes_won"] = df["market_ticker"].map(settlements)
    df = df[df["yes_won"].notna() & df["pred_p_no"].notna()].copy()
    df["no_won"] = (~df["yes_won"]).astype(int)
    print(f"  usable rows (pred parsed + settled): {len(df)}")

    pred = df["pred_p_no"].to_numpy(dtype=float)
    actual = df["no_won"].to_numpy(dtype=int)

    # Overall stats
    print("\n## overall")
    print(f"  mean pred_p_no:     {pred.mean():.4f}")
    print(f"  actual NO rate:     {actual.mean():.4f}")
    print(f"  diff (pred - actual): {pred.mean() - actual.mean():+.4f}")
    print(f"     (negative diff = model under-predicts NO probability)")

    # Calibration buckets
    print("\n## calibration buckets")
    print(f"  {'pred range':<14}  {'n':>5}  {'mean_pred':>9}  {'actual_no':>9}  {'diff':>7}")
    for row in calibration_buckets(pred, actual, n_bins=10):
        diff = row["actual_no_rate"] - row["mean_pred"]
        print(
            f"  [{row['pred_lo']:.2f}, {row['pred_hi']:.2f})  "
            f"{row['n']:>5}  {row['mean_pred']:>9.4f}  {row['actual_no_rate']:>9.4f}  {diff:>+7.4f}"
        )

    # Sign / direction test
    print("\n## sign / direction test")
    low = pred < 0.5
    high = pred >= 0.5
    low_rate = float(actual[low].mean()) if low.sum() > 0 else float("nan")
    high_rate = float(actual[high].mean()) if high.sum() > 0 else float("nan")
    print(f"  when pred_p_no < 0.5 (model: 'YES likely')  | n={int(low.sum()):>4}  | actual NO rate: {low_rate:.4f}")
    print(f"  when pred_p_no >= 0.5 (model: 'NO likely')  | n={int(high.sum()):>4}  | actual NO rate: {high_rate:.4f}")
    print()
    if low.sum() > 0 and high.sum() > 0:
        if high_rate > low_rate:
            print(f"  -> Model is POSITIVELY predictive (higher pred -> more NO wins) by {high_rate - low_rate:+.3f}")
        elif high_rate < low_rate:
            print(f"  -> Model is ANTI-PREDICTIVE (higher pred -> fewer NO wins) by {low_rate - high_rate:+.3f}")
        else:
            print(f"  -> Model is non-predictive (same rate either side)")

    # Discrimination
    print("\n## discrimination")
    auc = auc_binary(pred, actual)
    print(f"  AUC: {auc:.4f}")
    print(f"     0.5 = no discrimination")
    print(f"     >0.5 = pred_p_no positively predicts NO winning")
    print(f"     <0.5 = pred_p_no ANTI-predicts (higher pred -> less likely NO)")

    print("\n## correlation")
    r = pearson(pred, actual.astype(float))
    print(f"  Pearson r(pred_p_no, no_won): {r:+.4f}")

    print("\n## Brier score")
    b = brier_score(pred, actual)
    print(f"  Brier (pred_p_no vs no_won): {b:.4f}  (lower = better; 0.25 = always-predict-0.5 baseline)")

    print("\n## interpretation hints")
    print(f"  - If AUC ~ 0.5 and Brier ~ 0.25: model has no real signal.")
    print(f"  - If AUC < 0.45: model is anti-predictive (consistent fix: invert pred OR helper).")
    print(f"  - If AUC > 0.55 but mean pred is heavily skewed: model has signal but bad calibration.")
    print(f"  - Check calibration buckets: ideal is `actual_no` close to `mean_pred` within each.")


if __name__ == "__main__":
    main()
