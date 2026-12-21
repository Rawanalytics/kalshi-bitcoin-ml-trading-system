"""v1 meta-classifier: trained on bear-flow signals with HTS-outcome labels.

Differences from earlier train_meta_v1.py:
  - Label = bet_won (NO won under HTS execution), NOT directional accuracy
  - Restricted to bear-flow signals only (the leg with edge)
  - Reports meta-filtered PnL at various confidence thresholds vs unfiltered baseline
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import log_loss

import lightgbm as lgb

from zoneinfo import ZoneInfo

from src.data.tick_store import TickStore
from src.data.bars import dollar_bars
from src.features.order_flow import flow_zscore_at_bars, compute_flow_signals
from src.features.engineering import extract_features

ET = ZoneInfo("America/New_York")


def market_close_for_signal(signal_ts: pd.Timestamp) -> pd.Timestamp:
    minute = signal_ts.minute
    next_offset = 15 - (minute % 15)
    target = (signal_ts + pd.Timedelta(minutes=next_offset)).replace(second=0, microsecond=0)
    return target.replace(minute=(target.minute // 15) * 15)


def construct_ticker(close_ts_utc: pd.Timestamp) -> str:
    et = close_ts_utc.to_pydatetime().astimezone(ET)
    return (f"KXBTC15M-{et.strftime('%y')}{et.strftime('%b').upper()}"
            f"{et.strftime('%d')}{et.strftime('%H%M')}-{et.strftime('%M')}")


def load_kalshi_candles(base: Path) -> dict:
    files = sorted(base.glob("*/*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["end_period_ts"] = pd.to_datetime(df["end_period_ts"], utc=True)
    return {t: g.sort_values("end_period_ts").reset_index(drop=True)
            for t, g in df.groupby("market_ticker")}


def get_yes_won(market_candles: pd.DataFrame) -> bool | None:
    if market_candles.empty:
        return None
    last = market_candles.iloc[-1]
    last_yes = last.get("yes_close")
    if pd.isna(last_yes):
        last_yes = last.get("yes_bid_close") or last.get("yes_ask_close")
    if pd.isna(last_yes):
        return None
    return bool(last_yes >= 50)


def get_entry_yes(market_trades: pd.DataFrame, signal_ts: pd.Timestamp) -> int | None:
    if market_trades is None or market_trades.empty:
        return None
    after = market_trades[market_trades["ts"] >= signal_ts]
    if after.empty:
        return None
    return int(after.iloc[0]["yes_price"])


def load_market_trades_local(base: Path, ticker: str) -> pd.DataFrame | None:
    files = list(base.glob(f"*/{ticker}.parquet"))
    if not files:
        return None
    df = pd.read_parquet(files[0])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df.sort_values("ts").reset_index(drop=True)

logging.basicConfig(level=logging.WARNING)
console = Console()


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i+1])
        if mask.sum() == 0:
            continue
        bin_p = probs[mask].mean()
        bin_y = labels[mask].mean()
        ece += (mask.sum() / n) * abs(bin_p - bin_y)
    return float(ece)


def main(hours: int, threshold: float, window_s: int, val_frac: float) -> None:
    # 1. Compute everything from scratch (BTC ticks -> bars -> bear-flow signals)
    console.print("[bold]Loading BTC ticks + computing signals...[/]")
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=hours)
    store = TickStore(Path("data"), exchange="coinbase", product="BTC-USD")
    ticks = store.read_range(start, end).sort_values("ts").reset_index(drop=True)
    bars = dollar_bars(ticks, 50_000)
    bars_sorted = bars.sort_values("close_ts").reset_index(drop=True)

    flow_z = flow_zscore_at_bars(ticks, bars_sorted, window_s=window_s, rolling_bars=200)
    sigs = compute_flow_signals(flow_z, threshold=threshold)
    bear_idx = np.where(sigs.to_numpy() == -1)[0]
    console.print(f"  {len(bear_idx)} bear-flow signals")

    # 2. For each signal: features + Kalshi outcome + entry price
    candles_by_market = load_kalshi_candles(Path("data/kalshi/candles"))
    trades_base = Path("data/kalshi/trades")

    feature_rows = []
    n_skipped = 0
    for i in bear_idx:
        if i < 60:
            n_skipped += 1
            continue
        signal_ts = pd.Timestamp(bars_sorted["close_ts"].iloc[i])
        if signal_ts.tzinfo is None:
            signal_ts = signal_ts.tz_localize("UTC")
        market_close = market_close_for_signal(signal_ts)
        ticker = construct_ticker(market_close)

        mc = candles_by_market.get(ticker)
        if mc is None or mc.empty:
            n_skipped += 1
            continue
        yes_won = get_yes_won(mc)
        if yes_won is None:
            n_skipped += 1
            continue

        market_trades = load_market_trades_local(trades_base, ticker)
        entry_yes = get_entry_yes(market_trades, signal_ts)
        if entry_yes is None:
            n_skipped += 1
            continue

        feat = extract_features(bars_sorted, int(i), primary_signal=-1)
        if feat is None:
            n_skipped += 1
            continue

        # HTS PnL: bet NO at entry_yes price; payout 100 if NO won, else 0
        # NO entry cost = 100 - entry_yes. Net PnL: payout - cost - fee
        no_entry_cost = 100.0 - entry_yes
        no_payoff = 100.0 if not yes_won else 0.0
        pnl_net = no_payoff - no_entry_cost - 3.0  # 3c fee

        d = {
            "ret_1": feat.ret_1, "ret_3": feat.ret_3, "ret_5": feat.ret_5, "ret_10": feat.ret_10,
            "vol_10": feat.vol_10, "vol_30": feat.vol_30,
            "z_10": feat.z_10, "z_30": feat.z_30, "z_60": feat.z_60,
            "volume_ratio_10": feat.volume_ratio_10,
            "hour_sin": feat.hour_sin, "hour_cos": feat.hour_cos,
            "label": int(not yes_won),
            "pnl_net_hts": pnl_net,
            "signal_ts": signal_ts,
        }
        feature_rows.append(d)
    console.print(f"  {len(feature_rows)} signals with features+outcome (skipped {n_skipped})")

    df = pd.DataFrame(feature_rows)
    console.print(f"  {len(df):,} signals with full features")
    if len(df) < 200:
        console.print("[red]Not enough samples for meta-classifier training.[/]")
        return

    # 3. Time-based split: oldest 60% train, next 20% calibrate, last 20% validate
    df = df.sort_values("signal_ts").reset_index(drop=True)
    n = len(df)
    n_train = int(n * 0.6)
    n_cal = int(n * 0.2)
    train_df = df.iloc[:n_train]
    cal_df = df.iloc[n_train:n_train + n_cal]
    val_df = df.iloc[n_train + n_cal:]

    feature_cols = [c for c in df.columns if c not in ("label", "pnl_net_hts", "signal_ts")]
    console.print(f"\n[bold]Splits (time-ordered):[/]")
    console.print(f"  train: {len(train_df)} ({train_df['label'].mean():.3f} pos rate)")
    console.print(f"  cal:   {len(cal_df)} ({cal_df['label'].mean():.3f} pos rate)")
    console.print(f"  val:   {len(val_df)} ({val_df['label'].mean():.3f} pos rate)")

    # 4. Train LightGBM
    X_train = train_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df["label"].to_numpy()
    X_cal = cal_df[feature_cols].to_numpy(dtype=float)
    y_cal = cal_df["label"].to_numpy()
    X_val = val_df[feature_cols].to_numpy(dtype=float)
    y_val = val_df["label"].to_numpy()

    console.print(f"\n[bold]Training LightGBM...[/]")
    model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        num_leaves=15, min_child_samples=20, verbose=-1,
    )
    model.fit(X_train, y_train)

    # Calibration
    raw_cal = model.predict_proba(X_cal)[:, 1]
    raw_val = model.predict_proba(X_val)[:, 1]

    # Try both Platt and isotonic, pick by ECE on cal set
    # sklearn 1.6+: FrozenEstimator wraps a pre-trained model so CalibratedClassifierCV
    # treats it as fixed (no further fitting of the base estimator).
    frozen = FrozenEstimator(model)
    platt = CalibratedClassifierCV(frozen, method="sigmoid", cv=2).fit(X_cal, y_cal)
    iso = CalibratedClassifierCV(frozen, method="isotonic", cv=2).fit(X_cal, y_cal)
    p_platt_val = platt.predict_proba(X_val)[:, 1]
    p_iso_val = iso.predict_proba(X_val)[:, 1]

    ece_raw = expected_calibration_error(raw_val, y_val)
    ece_platt = expected_calibration_error(p_platt_val, y_val)
    ece_iso = expected_calibration_error(p_iso_val, y_val)

    console.print(f"\n[bold]Calibration ECE on val set (lower = better):[/]")
    cal_t = Table()
    cal_t.add_column("variant"); cal_t.add_column("ECE")
    cal_t.add_row("raw", f"{ece_raw:.4f}")
    cal_t.add_row("Platt", f"{ece_platt:.4f}")
    cal_t.add_row("isotonic", f"{ece_iso:.4f}")
    console.print(cal_t)

    # Pick best
    if ece_iso <= ece_platt:
        p_val = p_iso_val
        chosen = "isotonic"
    else:
        p_val = p_platt_val
        chosen = "Platt"
    console.print(f"  selected calibrator: {chosen}")

    # 5. Threshold sweep on val set
    console.print(f"\n[bold]Threshold sweep - val set (n={len(val_df)}):[/]")
    base_pnl = val_df["pnl_net_hts"].mean()
    base_hit = val_df["label"].mean()
    console.print(f"  unfiltered baseline: PnL={base_pnl:+.2f}c, hit rate={base_hit:.3f}")

    sweep_t = Table()
    sweep_t.add_column("threshold")
    sweep_t.add_column("n kept")
    sweep_t.add_column("% kept")
    sweep_t.add_column("hit rate")
    sweep_t.add_column("avg PnL (c)")
    sweep_t.add_column("vs base")
    for thresh in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
        keep = p_val > thresh
        n_keep = int(keep.sum())
        if n_keep == 0:
            continue
        hr = float(y_val[keep].mean())
        pnl_kept = float(val_df["pnl_net_hts"].to_numpy()[keep].mean())
        sweep_t.add_row(
            f"{thresh:.2f}", f"{n_keep}", f"{100*n_keep/len(val_df):.0f}%",
            f"{hr:.3f}", f"{pnl_kept:+.2f}", f"{pnl_kept - base_pnl:+.2f}"
        )
    console.print(sweep_t)

    # 6. Feature importances
    console.print(f"\n[bold]Feature importance:[/]")
    fi = model.feature_importances_
    fi_norm = fi / fi.sum() if fi.sum() > 0 else fi
    fi_t = Table()
    fi_t.add_column("feature")
    fi_t.add_column("importance")
    for f, v in sorted(zip(feature_cols, fi_norm), key=lambda x: -x[1]):
        fi_t.add_row(f, f"{v:.3f}")
    console.print(fi_t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=168)
    ap.add_argument("--threshold", type=float, default=3.0)
    ap.add_argument("--window-s", type=int, default=60)
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args()
    main(hours=args.hours, threshold=args.threshold, window_s=args.window_s,
         val_frac=args.val_frac)
