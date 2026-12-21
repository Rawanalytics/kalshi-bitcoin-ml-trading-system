#!/usr/bin/env python3
"""The walk-forward gate experiment (docs/walk_forward_evaluation.md).

Question: does any fresh walk-forward model show forward edge vs the market
price, at harness prices? PASS/FAIL rule written down before the run.

Design: one row per (market, candle-minute) with executable quotes; features
from v12's own pipeline (dollar bars from ticks -> extract_features + regime)
plus inline market/moneyness features; label = NO won. Walk-forward LightGBM
retrains; per-market first-trigger trading; fills priced by the harness.

Run:  python3 scripts/gate_experiment.py --quick   (shakeout: subsample)
      python3 scripts/gate_experiment.py           (full)
"""
from __future__ import annotations

import argparse, dataclasses, math, random, sqlite3, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.data.tick_store import TickStore
from src.data.bars import dollar_bars
from src.features.engineering import extract_features
from src.features.regime import compute_regime_features, REGIME_FEATURE_COLS

sys.path.insert(0, "scripts")
from harness import CandleStore, taker_fee_c, settlements, boot_ci

random.seed(42); np.random.seed(42)
THRESHOLDS = [0.05, 0.10, 0.15]
EMBARGO_H = 1


def build_rows(quick: bool):
    store = CandleStore()
    settle = settlements()
    tickers = sorted(set(store.index) & set(settle))
    if quick:
        tickers = tickers[::5]
    print(f"markets: {len(tickers)}")

    print("loading ticks 2026-05-21 -> 2026-06-15 ...")
    ts_store = TickStore(Path("data"), exchange="coinbase", product="BTC-USD")
    ticks = ts_store.read_range(pd.Timestamp("2026-05-21", tz="UTC"),
                                pd.Timestamp("2026-06-15", tz="UTC")).sort_values("ts").reset_index(drop=True)
    print(f"  {len(ticks):,} ticks")
    bars = dollar_bars(ticks, 50_000).sort_values("close_ts").reset_index(drop=True)
    bars["close_ts"] = pd.to_datetime(bars["close_ts"], utc=True)
    print(f"  {len(bars):,} dollar bars")
    try:
        reg = compute_regime_features(bars)
        reg = reg.reindex(bars.index)
    except Exception as e:
        print(f"  regime features skipped: {e}")
        reg = None
    bar_ts = pd.DatetimeIndex(bars["close_ts"]).asi8
    tick_ts = pd.DatetimeIndex(pd.to_datetime(ticks["ts"], utc=True)).asi8
    tick_px = ticks["price"].to_numpy(dtype=float)

    def btc_at(t: pd.Timestamp) -> float | None:
        i = np.searchsorted(tick_ts, t.value) - 1
        return float(tick_px[i]) if i >= 0 else None

    # settlement history (streak / bias features), ordered by settle time
    con = sqlite3.connect("file:data/settlements_unified.sqlite?mode=ro", uri=True)
    hist = sorted(con.execute("SELECT settled_at, yes_won FROM settlements"), key=lambda r: r[0])
    hist_ts = [r[0] for r in hist]; hist_yw = [int(r[1]) for r in hist]

    rows = []
    skipped = 0
    for n, tkr in enumerate(tickers):
        if n % 200 == 0:
            print(f"  market {n}/{len(tickers)}  rows={len(rows)}")
        df = store.market(tkr)
        if df is None or len(df) < 6:
            skipped += 1; continue
        yw = settle[tkr]
        close_ts = df.end_period_ts.iloc[-1]
        open_ts = df.end_period_ts.iloc[0] - pd.Timedelta(minutes=1)
        btc_open = btc_at(open_ts)
        if btc_open is None:
            skipped += 1; continue
        from bisect import bisect_left
        hi = bisect_left(hist_ts, str(open_ts - pd.Timedelta(minutes=1)))
        recent = hist_yw[max(0, hi - 50):hi]
        streak = 0
        for v in reversed(recent):
            if streak == 0: streak = 1 if v else -1
            elif (v and streak > 0) or ((not v) and streak < 0): streak += 1 if v else -1
            else: break
        bias50 = (sum(1 - x for x in recent) / len(recent)) if recent else 0.5
        for r in df.itertuples():
            t = r.end_period_ts
            mins_left = (close_ts - t).total_seconds() / 60.0
            if mins_left < 1 or (int(r.yes_bid_close) <= 1 and int(r.yes_ask_close) >= 99):
                continue
            bi = int(np.searchsorted(bar_ts, t.value)) - 1
            fv = extract_features(bars, bi, 1) if bi > 0 else None
            if fv is None:
                continue
            d = dataclasses.asdict(fv) if dataclasses.is_dataclass(fv) else dict(vars(fv))
            d = {k: v for k, v in d.items() if isinstance(v, (int, float, np.floating, np.integer))}
            if reg is not None and bi < len(reg):
                for c in REGIME_FEATURE_COLS:
                    d[c] = reg[c].iloc[bi] if c in reg else np.nan
            btc_now = btc_at(t)
            if btc_now is None:
                continue
            move = (btc_now - btc_open) / btc_open
            vol30 = max(d.get("vol_30", 0.0) or 0.0, 1e-6)
            d.update(dict(
                pct_move_since_open=move,
                bs_d1=move / (vol30 * math.sqrt(max(mins_left, 1.0))),
                minutes_to_close=mins_left,
                yes_mid=(int(r.yes_bid_close) + int(r.yes_ask_close)) / 2.0,
                spread=int(r.yes_ask_close) - int(r.yes_bid_close),
                current_streak_signed=streak, settlement_bias_50=bias50,
                mkt_p_no=(100 - (int(r.yes_bid_close) + int(r.yes_ask_close)) / 2.0) / 100.0,
            ))
            rows.append(dict(tkr=tkr, ts=t, close_ts=close_ts, label_no=1 - yw,
                             yes_bid=int(r.yes_bid_close), yes_ask=int(r.yes_ask_close), **d))
    print(f"rows: {len(rows)}   skipped markets: {skipped}")
    return pd.DataFrame(rows)


def run(df: pd.DataFrame, quick: bool):
    import lightgbm as lgb
    feat_cols = [c for c in df.columns if c not in
                 ("tkr", "ts", "close_ts", "label_no", "yes_bid", "yes_ask")]
    df = df.sort_values(["close_ts", "tkr", "ts"]).reset_index(drop=True)
    from sklearn.metrics import roc_auc_score
    print("\nDIAG - market-price AUC by minutes_to_close (pooled rows):")
    for lo_b, hi_b in [(12, 99), (9, 12), (6, 9), (3, 6), (1, 3)]:
        d = df[(df.minutes_to_close >= lo_b) & (df.minutes_to_close < hi_b)]
        if d.label_no.nunique() == 2:
            print(f"  [{lo_b:2d},{hi_b:2d}) n={len(d):6d}  AUC(mkt_p_no) {roc_auc_score(d.label_no, d.mkt_p_no):.3f}")
    mkts = df.drop_duplicates("tkr")[["tkr", "close_ts"]].reset_index(drop=True)
    day = mkts.close_ts.dt.floor("D")
    fold_starts = sorted(day.unique())[7:]          # first 7 days = min training
    step = 5 if quick else 3
    fold_starts = fold_starts[::step]
    print(f"features: {len(feat_cols)} | markets: {len(mkts)} | folds: {len(fold_starts)} (step {step}d)")

    all_trades, auc_rows = [], []
    for fs in fold_starts:
        fe = fs + pd.Timedelta(days=step)
        tr = df[df.close_ts < fs - pd.Timedelta(hours=EMBARGO_H)]
        te = df[(df.close_ts >= fs) & (df.close_ts < fe)]
        if len(tr) < 2000 or te.tkr.nunique() < 20:
            continue
        m = lgb.LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05,
                               min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                               verbose=-1, random_state=42)
        m.fit(tr[feat_cols], tr.label_no)
        p = m.predict_proba(te[feat_cols])[:, 1]
        te = te.assign(pred=p)
        # market-level AUC on EARLY-window rows only (minutes_to_close >= 12)
        first = te[te.minutes_to_close >= 12].groupby("tkr").first()
        try:
            a_m = roc_auc_score(first.label_no, first.pred)
            a_k = roc_auc_score(first.label_no, first.mkt_p_no)
        except ValueError:
            a_m = a_k = float("nan")
        auc_rows.append((str(fs.date()), first.shape[0], a_m, a_k))
        # first-trigger trading per market
        for tkr, g in te.groupby("tkr"):
            g = g.sort_values("ts")
            for r in g.itertuples():
                edge = r.pred - r.mkt_p_no
                th = next((t for t in THRESHOLDS if abs(edge) > t), None)
                if th is None:
                    continue
                if edge > 0:
                    side, px = "no", min(99, 100 - r.yes_bid + 1)
                else:
                    side, px = "yes", min(99, r.yes_ask + 1)
                fee = taker_fee_c(px)
                won = (side == "no") == bool(r.label_no)
                pnl = (100 - px - fee) if won else (-px - fee)
                all_trades.append(dict(fold=str(fs.date()), tkr=tkr, side=side,
                                       thr=max(t for t in THRESHOLDS if abs(edge) > t),
                                       px=px, pnl=pnl))
                break
    print("\nfold | test_mkts | AUC_model | AUC_market")
    for f, n, am, ak in auc_rows:
        print(f"  {f} | {n:4d} | {am:.3f} | {ak:.3f}")
    if not all_trades:
        print("NO TRADES FIRED")
        return
    td = pd.DataFrame(all_trades)
    print(f"\ntrades: {len(td)} (one per market) | sides: {td.side.value_counts().to_dict()}")
    for thr in THRESHOLDS:
        d = td[td.thr >= thr]
        if len(d) >= 10:
            lo, hi = boot_ci(d.pnl.tolist())
            print(f"  edge>{thr:.2f}: n={len(d):4d}  EV {d.pnl.mean():+6.2f} c/ct  CI [{lo:+.1f},{hi:+.1f}]  win {100*( d.pnl>0).mean():.0f}%")
    print("\nper-fold EV (all trades):")
    print(td.groupby("fold").pnl.agg(["count", "mean"]).to_string())
    print("\nPASS bar (pre-registered): AUC_model > AUC_market on forward folds AND")
    print("EV CI > 0 at conservative-style pricing, consistent across folds.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    d = build_rows(args.quick)
    if len(d):
        run(d, args.quick)
