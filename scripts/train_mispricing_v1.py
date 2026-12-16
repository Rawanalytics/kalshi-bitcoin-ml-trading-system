"""Mispricing framework v1 - symmetric, both-side, model-vs-market.

The pivot from prior order-flow work. Instead of triggering on a directional
flow signal and betting one side with HTS, we:

  1. At every dollar bar, extract features (price/vol/z + 9 regime features).
  2. Pre-compute the Kalshi market-implied P(NO wins) at that moment from the
     first trade at or after the bar's close timestamp:
         market_implied_P_no = (100 - entry_yes) / 100
  3. Train a calibrated classifier model_P_no(features) on time-ordered data.
  4. At every val bar, compute gap = model_P_no - market_implied_P_no.
         gap > +buffer -> bet NO (model thinks NO is underpriced)
         gap < -buffer -> bet YES (model thinks YES is underpriced)
         else -> no trade
  5. Execute hold-to-settlement (HTS) for v1; TB execution comes in v2.
  6. Report: trades made, hit rate per side, avg PnL per side, total PnL,
     per-day stability across buffer thresholds.

This is the type of strategy a friend of mine trades. v1 is a skeleton - no Ch4
sample weights, no CUSUM, no purged k-fold yet. Goal of v1: see if the
mispricing framing (model-vs-market gap as decision rule, both sides, every bar
as candidate) shows any edge that the directional-flow framing missed.

If v1 shows positive edge -> continue with TB execution (v2) + AFML rigor (v3).
If v1 shows zero edge under HTS -> likely TB execution is the missing piece;
   add it before declaring framework dead.
If v1 + v2 (TB) both fail -> framework class itself doesn't carry edge with
   our current features; pivot to a different signal class (Kalshi-side
   microstructure, whale flow, cross-venue).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

import lightgbm as lgb

from src.data.tick_store import TickStore
from src.data.bars import dollar_bars
from src.features.engineering import extract_features
from src.features.regime import compute_regime_features, REGIME_FEATURE_COLS

logging.basicConfig(level=logging.WARNING)
console = Console()
ET = ZoneInfo("America/New_York")


# --- Kalshi ticker / outcome plumbing (shared with prior scripts) ----------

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


def preload_market_trades(trades_base: Path) -> dict:
    """One-time load all per-market trade parquets into memory, keyed by ticker.

    Each value is a sorted (ts ascending) DataFrame with at least 'ts' and
    'yes_price' columns. Skips files that fail to read (e.g. iCloud/keychain
    issues we hit in earlier runs).
    """
    out = {}
    files = sorted(trades_base.glob("*/*.parquet"))
    skipped = 0
    for f in files:
        ticker = f.stem
        try:
            df = pd.read_parquet(f, columns=["ts", "yes_price"])
        except Exception:
            skipped += 1
            continue
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df.sort_values("ts").reset_index(drop=True)
        out[ticker] = df
    if skipped:
        console.print(f"  [yellow]Skipped {skipped} unreadable trade parquet files[/]")
    return out


def lookup_entry_yes(market_trades: dict, ticker: str, signal_ts: pd.Timestamp) -> int | None:
    """First trade's yes_price at or after signal_ts. None if no such trade.

    Uses pandas Series.searchsorted (tz-safe) - numpy.searchsorted on object
    arrays of tz-aware Timestamps fails on the tz-aware/naive comparison.
    """
    df = market_trades.get(ticker)
    if df is None or df.empty:
        return None
    pos = int(df["ts"].searchsorted(signal_ts, side="left"))
    if pos >= len(df):
        return None
    return int(df["yes_price"].iloc[pos])


# --- Dataset assembly ------------------------------------------------------

def build_dataset(hours: int) -> pd.DataFrame:
    console.print(f"[bold]Loading data + features over {hours}h...[/]")
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=hours)
    store = TickStore(Path("data"), exchange="coinbase", product="BTC-USD")
    ticks = store.read_range(start, end).sort_values("ts").reset_index(drop=True)
    console.print(f"  {len(ticks):,} ticks")

    bars = dollar_bars(ticks, 50_000)
    bars_sorted = bars.sort_values("close_ts").reset_index(drop=True)
    console.print(f"  {len(bars_sorted):,} dollar bars")

    regime_df = compute_regime_features(bars_sorted)
    console.print(f"  regime features computed")

    candles_by_market = load_kalshi_candles(Path("data/kalshi/candles"))
    console.print(f"  {len(candles_by_market):,} markets in candles")

    console.print(f"  pre-loading per-market trade data...")
    market_trades = preload_market_trades(Path("data/kalshi/trades"))
    console.print(f"  {len(market_trades):,} markets with trade data")

    console.print(f"  walking bars + assembling rows...")
    rows = []
    n_skipped_no_market = 0
    n_skipped_no_outcome = 0
    n_skipped_no_entry = 0
    n_skipped_no_features = 0

    for i in range(len(bars_sorted)):
        if i < 60:
            continue
        signal_ts = pd.Timestamp(bars_sorted["close_ts"].iloc[i])
        if signal_ts.tzinfo is None:
            signal_ts = signal_ts.tz_localize("UTC")
        market_close = market_close_for_signal(signal_ts)
        ticker = construct_ticker(market_close)

        mc = candles_by_market.get(ticker)
        if mc is None or mc.empty:
            n_skipped_no_market += 1
            continue
        yes_won = get_yes_won(mc)
        if yes_won is None:
            n_skipped_no_outcome += 1
            continue
        entry_yes = lookup_entry_yes(market_trades, ticker, signal_ts)
        if entry_yes is None:
            n_skipped_no_entry += 1
            continue

        # Reuse v1 feature extractor. Pass primary_signal=1 as a placeholder -
        # the function rejects 0 (engineering.py enforces +/-1), but
        # we exclude primary_signal from FEATURE_COLS so the value isn't used.
        feat = extract_features(bars_sorted, int(i), primary_signal=1)
        if feat is None:
            n_skipped_no_features += 1
            continue
        regime_feat = regime_df.iloc[int(i)].to_dict()

        rows.append({
            "ret_1": feat.ret_1, "ret_3": feat.ret_3, "ret_5": feat.ret_5, "ret_10": feat.ret_10,
            "vol_10": feat.vol_10, "vol_30": feat.vol_30,
            "z_10": feat.z_10, "z_30": feat.z_30, "z_60": feat.z_60,
            "volume_ratio_10": feat.volume_ratio_10,
            "hour_sin": feat.hour_sin, "hour_cos": feat.hour_cos,
            **{c: regime_feat[c] for c in REGIME_FEATURE_COLS},
            "signal_ts": signal_ts,
            "market_ticker": ticker,
            "entry_yes": entry_yes,
            "market_implied_P_no": (100.0 - entry_yes) / 100.0,
            "yes_won": yes_won,
            "label_no_wins": int(not yes_won),
        })

    console.print(
        f"  built {len(rows):,} rows (skipped: {n_skipped_no_market} no-market, "
        f"{n_skipped_no_outcome} no-outcome, {n_skipped_no_entry} no-entry, "
        f"{n_skipped_no_features} no-features)"
    )
    return pd.DataFrame(rows)


# --- Train + evaluate ------------------------------------------------------

FEATURE_COLS = (
    [
        "ret_1", "ret_3", "ret_5", "ret_10",
        "vol_10", "vol_30",
        "z_10", "z_30", "z_60",
        "volume_ratio_10",
        "hour_sin", "hour_cos",
    ]
    + REGIME_FEATURE_COLS
)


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


def evaluate_buffer(val_df: pd.DataFrame, buffer: float) -> dict:
    """For one buffer value, simulate trades both sides + compute PnL stats."""
    gap = val_df["predicted_P_no"] - val_df["market_implied_P_no"]

    # NO trades: model thinks NO is more likely than market -> buy NO
    no_mask = gap > buffer
    no_trades = val_df[no_mask].copy()
    # PnL bet NO: payoff = 100*(1-yes_won), cost = (100-entry_yes), fee=3
    no_pnl = (
        100.0 * (1 - no_trades["yes_won"].astype(int)).to_numpy()
        - (100.0 - no_trades["entry_yes"].to_numpy())
        - 3.0
    )

    # YES trades: model thinks YES is more likely than market -> buy YES
    yes_mask = gap < -buffer
    yes_trades = val_df[yes_mask].copy()
    # PnL bet YES: payoff = 100*yes_won, cost = entry_yes, fee=3
    yes_pnl = (
        100.0 * yes_trades["yes_won"].astype(int).to_numpy()
        - yes_trades["entry_yes"].to_numpy()
        - 3.0
    )

    n_no = len(no_pnl)
    n_yes = len(yes_pnl)
    all_pnl = np.concatenate([no_pnl, yes_pnl]) if (n_no + n_yes) > 0 else np.array([])

    # Per-day stability across both sides combined
    if all_pnl.size > 0:
        all_ts = pd.concat([no_trades["signal_ts"], yes_trades["signal_ts"]], ignore_index=True)
        all_ts = pd.to_datetime(all_ts, utc=True)
        daily = pd.Series(all_pnl).groupby(all_ts.dt.date).sum()
        pct_pos_days = float((daily > 0).mean())
        n_days = len(daily)
        std_daily = float(daily.std()) if n_days > 1 else 0.0
    else:
        pct_pos_days = 0.0
        n_days = 0
        std_daily = 0.0

    return {
        "buffer": buffer,
        "n_no": n_no, "n_yes": n_yes, "n_total": n_no + n_yes,
        "no_hit_rate": float((1 - no_trades["yes_won"].astype(int)).mean()) if n_no else float("nan"),
        "yes_hit_rate": float(yes_trades["yes_won"].astype(int).mean()) if n_yes else float("nan"),
        "no_avg_pnl": float(no_pnl.mean()) if n_no else float("nan"),
        "yes_avg_pnl": float(yes_pnl.mean()) if n_yes else float("nan"),
        "total_pnl": float(all_pnl.sum()) if all_pnl.size else 0.0,
        "avg_pnl_combined": float(all_pnl.mean()) if all_pnl.size else float("nan"),
        "pct_pos_days": pct_pos_days,
        "std_daily": std_daily,
        "n_days": n_days,
    }


def main(hours: int) -> None:
    df = build_dataset(hours)
    if len(df) < 500:
        console.print(f"[red]Only {len(df)} rows assembled - not enough for training.[/]")
        return

    df = df.sort_values("signal_ts").reset_index(drop=True)
    n = len(df)
    n_train = int(n * 0.6)
    n_cal = int(n * 0.2)
    train_df = df.iloc[:n_train]
    cal_df = df.iloc[n_train:n_train + n_cal]
    val_df = df.iloc[n_train + n_cal:].reset_index(drop=True)

    console.print(f"\n[bold]Splits:[/]")
    console.print(f"  train: {len(train_df):,}  ({train_df['label_no_wins'].mean():.3f} NO-wins rate)")
    console.print(f"  cal:   {len(cal_df):,}  ({cal_df['label_no_wins'].mean():.3f} NO-wins rate)")
    console.print(f"  val:   {len(val_df):,}  ({val_df['label_no_wins'].mean():.3f} NO-wins rate)")

    X_train = train_df[FEATURE_COLS].to_numpy(dtype=float)
    y_train = train_df["label_no_wins"].to_numpy()
    X_cal = cal_df[FEATURE_COLS].to_numpy(dtype=float)
    y_cal = cal_df["label_no_wins"].to_numpy()
    X_val = val_df[FEATURE_COLS].to_numpy(dtype=float)
    y_val = val_df["label_no_wins"].to_numpy()

    console.print(f"\n[bold]Training LightGBM (P(NO wins) | features)...[/]")
    model = lgb.LGBMClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        num_leaves=15, min_child_samples=30, verbose=-1,
    )
    model.fit(X_train, y_train)

    frozen = FrozenEstimator(model)
    iso = CalibratedClassifierCV(frozen, method="isotonic", cv=2).fit(X_cal, y_cal)
    val_df["predicted_P_no"] = iso.predict_proba(X_val)[:, 1]

    raw_p = model.predict_proba(X_val)[:, 1]
    ece_raw = expected_calibration_error(raw_p, y_val)
    ece_iso = expected_calibration_error(val_df["predicted_P_no"].to_numpy(), y_val)
    console.print(f"\n[bold]Calibration ECE on val:[/]")
    console.print(f"  raw:      {ece_raw:.4f}")
    console.print(f"  isotonic: {ece_iso:.4f}")

    # Diagnostic: how often is model_p > implied vs <?
    gap = val_df["predicted_P_no"] - val_df["market_implied_P_no"]
    console.print(f"\n[bold]Gap (model_P_no - market_implied_P_no) on val:[/]")
    console.print(
        f"  mean: {gap.mean():+.4f}, std: {gap.std():.4f}, "
        f"P5: {gap.quantile(0.05):+.4f}, P95: {gap.quantile(0.95):+.4f}"
    )
    console.print(
        f"  fraction |gap| > 0.02: {(gap.abs() > 0.02).mean():.3f}, "
        f"> 0.05: {(gap.abs() > 0.05).mean():.3f}, "
        f"> 0.10: {(gap.abs() > 0.10).mean():.3f}"
    )

    # Buffer sweep
    console.print(f"\n[bold]Mispricing buffer sweep (HTS execution, both sides):[/]")
    buffers = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15]
    t = Table()
    for col in [
        "buffer", "n NO", "n YES", "n total",
        "NO hit %", "YES hit %",
        "NO avg c", "YES avg c",
        "all avg c", "total c",
        "% pos days", "n days",
    ]:
        t.add_column(col)

    for buf in buffers:
        r = evaluate_buffer(val_df, buf)
        t.add_row(
            f"{buf:.2f}",
            f"{r['n_no']}", f"{r['n_yes']}", f"{r['n_total']}",
            f"{100*r['no_hit_rate']:.1f}" if not np.isnan(r['no_hit_rate']) else "-",
            f"{100*r['yes_hit_rate']:.1f}" if not np.isnan(r['yes_hit_rate']) else "-",
            f"{r['no_avg_pnl']:+.2f}" if not np.isnan(r['no_avg_pnl']) else "-",
            f"{r['yes_avg_pnl']:+.2f}" if not np.isnan(r['yes_avg_pnl']) else "-",
            f"{r['avg_pnl_combined']:+.2f}" if not np.isnan(r['avg_pnl_combined']) else "-",
            f"{r['total_pnl']:+,.0f}",
            f"{100*r['pct_pos_days']:.0f}%",
            f"{r['n_days']}",
        )
    console.print(t)

    # Feature importance for diagnostics
    console.print(f"\n[bold]Feature importance (top 12):[/]")
    fi = model.feature_importances_
    fi_norm = fi / fi.sum() if fi.sum() > 0 else fi
    fi_t = Table()
    fi_t.add_column("feature")
    fi_t.add_column("importance")
    items = sorted(zip(FEATURE_COLS, fi_norm), key=lambda x: -x[1])[:12]
    for f, v in items:
        is_regime = "(R)" if f in REGIME_FEATURE_COLS else "   "
        fi_t.add_row(f"{is_regime} {f}", f"{v:.3f}")
    console.print(fi_t)

    console.print(
        f"\n[dim]Any buffer with avg PnL > 0c AND >50% positive days "
        f"AND meaningful sample size (>50 trades) is real edge worth pursuing. "
        f"If everything stays at -3c flat (= fee cost), the mispricing framing "
        f"alone doesn't help under HTS - TB execution is the next variable to test.[/]"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=720)
    args = ap.parse_args()
    main(hours=args.hours)
