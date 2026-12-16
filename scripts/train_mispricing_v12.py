"""Mispricing framework v12 - v11 + structural features + Kalshi's fee formula.

v12 keeps the dataset and the 5-fold purged cross-validation of v11 and changes
four things:
  - 8 structural features: bs_d1, bs_d1_abs, pct_move_since_open,
    secs_remaining, settlement_bias_50, current_streak_signed,
    signed_vol_z_60s, signed_vol_60s_raw
  - Kalshi's fee formula, which depends on the price (7% * p * (1-p) for takers,
    1.75% * p * (1-p) for makers), in place of the flat 3c of v9 to v11. The
    barrier simulation returns gross PnL and the fees are applied afterwards.
  - a confidence filter in the sweep: trade only when |predicted_P_no - 0.5|
    is above a threshold
  - the predictions and outcomes of each fold are cached on disk
    (data/v12_cache), so another sweep takes seconds

Earlier versions:
  v1        model-vs-market gap as the decision rule, both sides, hold to settlement
  v2        minutes_to_settlement as a feature, triple-barrier exit
  v3        sample weights for overlapping labels (each contract has total weight 1)
  v4-pilot  8 Kalshi orderbook features, on about 20 hours of orderbook data
  v5        8 cross-asset features (BTC returns against Kalshi price changes, 30 to 300 seconds)
  v6        the v5 and v4-pilot features together, on the days with orderbook data only
  v7        the same features on the full 30 days, orderbook features NaN where missing
  v8a       isotonic calibration removed
  v9        8 cross-venue features (Binance.US against Coinbase)
  v10       8 features on large Kalshi trades (whales)
  v11       purged k-fold cross-validation, deflated Sharpe ratio, PBO, volatility-scaled barriers
"""

from __future__ import annotations

import argparse
import logging
import os
import pickle
from dataclasses import dataclass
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
console = Console(width=200)  # wide so strategy-sweep tables don't truncate
ET = ZoneInfo("America/New_York")


# --- Kalshi plumbing (shared with prior scripts) --------------------------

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
    """Load all Kalshi candle parquets with retry-and-skip on iCloud timeouts.

    macOS iCloud may have evicted some files locally; reading them triggers
    a re-download which can time out. Read each file individually so one bad
    file doesn't take down the whole load.
    """
    files = sorted(base.glob("*/*.parquet"))
    frames = []
    n_skipped = 0
    for f in files:
        for attempt in range(3):
            try:
                frames.append(pd.read_parquet(f))
                break
            except (TimeoutError, OSError) as e:
                if attempt == 2:
                    n_skipped += 1
                    console.print(f"  [yellow]Skipping unreadable {f.name}: {e}[/]")
                else:
                    import time
                    time.sleep(2 ** attempt)
            except Exception as e:
                n_skipped += 1
                console.print(f"  [yellow]Error reading {f.name}: {e}[/]")
                break
    if n_skipped:
        console.print(f"  [yellow]Total candle files skipped: {n_skipped}[/]")
    if not frames:
        return {}
    df = pd.concat(frames, ignore_index=True)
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
    """Load all per-market trade parquets to memory, keyed by ticker."""
    out = {}
    files = sorted(trades_base.glob("*/*.parquet"))
    skipped = 0
    for f in files:
        ticker = f.stem
        try:
            # v10: load count + signed_count for whale-detection features.
            # Fall back gracefully if either column is missing in older parquets.
            try:
                df = pd.read_parquet(f, columns=["ts", "yes_price", "count", "signed_count"])
            except Exception:
                df = pd.read_parquet(f, columns=["ts", "yes_price"])
                df["count"] = 0
                df["signed_count"] = 0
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
    df = market_trades.get(ticker)
    if df is None or df.empty:
        return None
    pos = int(df["ts"].searchsorted(signal_ts, side="left"))
    if pos >= len(df):
        return None
    return int(df["yes_price"].iloc[pos])


# --- Kalshi orderbook plumbing (from v4-pilot) ----------------------------

import json

ORDERBOOK_FEATURE_COLS = [
    "ob_yes_bid",
    "ob_yes_ask",
    "ob_bid_ask_spread",
    "ob_yes_top_size",
    "ob_no_top_size",
    "ob_top_imbalance",
    "ob_total_depth",
    "ob_quote_age_seconds",
]


def preload_orderbook_snapshots(orderbook_base: Path) -> dict:
    """Load all orderbook snapshot parquets, group by ticker, sort by ts."""
    files = sorted(orderbook_base.glob("*/snapshots_*.parquet"))
    if not files:
        return {}
    frames = []
    for f in files:
        try:
            d = pd.read_parquet(f, columns=["ts", "market_ticker", "yes_levels_json", "no_levels_json"])
            frames.append(d)
        except Exception:
            continue
    if not frames:
        return {}
    df_all = pd.concat(frames, ignore_index=True)
    df_all["ts"] = pd.to_datetime(df_all["ts"], utc=True)
    out = {}
    for ticker, g in df_all.groupby("market_ticker"):
        g = g.sort_values("ts").reset_index(drop=True)
        out[ticker] = g
    return out


def parse_orderbook_levels(levels_json: str) -> dict:
    """Return {price_cents (int): size (float)} dict, or {} if empty/invalid."""
    if not levels_json or levels_json == "{}":
        return {}
    try:
        d = json.loads(levels_json)
        return {int(k): float(v) for k, v in d.items()}
    except Exception:
        return {}


def compute_orderbook_features(snap_row: pd.Series, signal_ts: pd.Timestamp) -> dict:
    """8 orderbook features for one trade given its nearest snapshot."""
    yes_levels = parse_orderbook_levels(snap_row["yes_levels_json"])
    no_levels = parse_orderbook_levels(snap_row["no_levels_json"])

    yes_bid = max(yes_levels.keys()) if yes_levels else float("nan")
    no_bid = max(no_levels.keys()) if no_levels else float("nan")
    yes_ask = (100.0 - no_bid) if no_levels else float("nan")
    spread = (yes_ask - yes_bid) if (yes_levels and no_levels) else float("nan")

    yes_top_size = yes_levels.get(int(yes_bid), 0.0) if yes_levels else 0.0
    no_top_size = no_levels.get(int(no_bid), 0.0) if no_levels else 0.0
    total_top = yes_top_size + no_top_size
    top_imbalance = (yes_top_size / total_top) if total_top > 0 else float("nan")

    total_depth = sum(yes_levels.values()) + sum(no_levels.values())
    quote_age = max(0.0, (signal_ts - snap_row["ts"]).total_seconds())

    return {
        "ob_yes_bid": yes_bid,
        "ob_yes_ask": yes_ask,
        "ob_bid_ask_spread": spread,
        "ob_yes_top_size": yes_top_size,
        "ob_no_top_size": no_top_size,
        "ob_top_imbalance": top_imbalance,
        "ob_total_depth": total_depth,
        "ob_quote_age_seconds": quote_age,
    }


def lookup_orderbook_snapshot(orderbook: dict, ticker: str, signal_ts: pd.Timestamp) -> pd.Series | None:
    """Most recent OB snapshot for ticker at or before signal_ts. None if none."""
    df = orderbook.get(ticker)
    if df is None or df.empty:
        return None
    pos = int(df["ts"].searchsorted(signal_ts, side="right")) - 1
    if pos < 0:
        return None
    return df.iloc[pos]


# --- Cross-asset latency-arb features (from v5) ---------------------------

# --- Cross-venue (Binance.US) features ---------------------------------

# --- Whale-detection features on Kalshi trades --------------------------

WHALE_FEATURE_COLS = [
    "whale_count_60s",
    "whale_count_300s",
    "whale_signed_flow_60s",
    "whale_signed_flow_300s",
    "whale_yes_minus_no_60s",
    "time_since_last_whale",
    "largest_recent_60s",
    "whale_intensity",
]


def compute_whale_threshold(
    market_trades_df: pd.DataFrame, signal_ts: pd.Timestamp,
    *, lookback: int = 1000, percentile: float = 95.0,
) -> float | None:
    """Whale threshold = 95th percentile of trade NOTIONAL in last `lookback` trades
    on this market BEFORE signal_ts. Returns None if too few trades."""
    if market_trades_df is None or market_trades_df.empty:
        return None
    pos = int(market_trades_df["ts"].searchsorted(signal_ts, side="left"))
    if pos < 50:   # need a baseline
        return None
    start = max(0, pos - lookback)
    counts = market_trades_df["count"].iloc[start:pos].to_numpy(dtype=float)
    yes_prices = market_trades_df["yes_price"].iloc[start:pos].to_numpy(dtype=float)
    # notional = count x price (in dollars per contract / 100)
    # but for percentile we just need consistent magnitude - count alone is fine
    if len(counts) < 50:
        return None
    return float(np.percentile(counts, percentile))


def compute_whale_features(
    market_trades_df: pd.DataFrame,
    signal_ts: pd.Timestamp,
    whale_threshold: float | None,
) -> dict:
    """Compute the 8 whale features for one trade.

    NaN-imputed where no baseline exists or no recent trades.
    """
    nan_result = {col: float("nan") for col in WHALE_FEATURE_COLS}
    if market_trades_df is None or market_trades_df.empty or whale_threshold is None:
        return nan_result

    sig_ts = pd.Timestamp(signal_ts)
    if sig_ts.tzinfo is None:
        sig_ts = sig_ts.tz_localize("UTC")

    # Trades in the last 60s and 300s
    win_60 = sig_ts - pd.Timedelta(seconds=60)
    win_300 = sig_ts - pd.Timedelta(seconds=300)

    pos_300 = int(market_trades_df["ts"].searchsorted(win_300, side="left"))
    pos_60 = int(market_trades_df["ts"].searchsorted(win_60, side="left"))
    pos_now = int(market_trades_df["ts"].searchsorted(sig_ts, side="left"))

    if pos_now <= pos_300:
        return nan_result

    # Slice the last 300s of trades
    trades_300 = market_trades_df.iloc[pos_300:pos_now]
    trades_60 = market_trades_df.iloc[pos_60:pos_now]

    # Whale mask
    counts_300 = trades_300["count"].to_numpy(dtype=float)
    counts_60 = trades_60["count"].to_numpy(dtype=float)
    is_whale_300 = counts_300 >= whale_threshold
    is_whale_60 = counts_60 >= whale_threshold

    out = dict(nan_result)
    out["whale_count_60s"] = float(is_whale_60.sum())
    out["whale_count_300s"] = float(is_whale_300.sum())

    # Signed flow: sum of (signed_count x yes_price) for whale trades
    # signed_count is +count if taker bought YES, -count if NO
    yp_60 = trades_60["yes_price"].to_numpy(dtype=float)
    yp_300 = trades_300["yes_price"].to_numpy(dtype=float)
    sc_60 = trades_60["signed_count"].to_numpy(dtype=float) if "signed_count" in trades_60.columns else counts_60
    sc_300 = trades_300["signed_count"].to_numpy(dtype=float) if "signed_count" in trades_300.columns else counts_300

    if is_whale_60.any():
        out["whale_signed_flow_60s"] = float(np.sum(sc_60[is_whale_60] * yp_60[is_whale_60]))
        # yes_minus_no count
        whale_signed = sc_60[is_whale_60]
        out["whale_yes_minus_no_60s"] = float(np.sign(whale_signed).sum())
    else:
        out["whale_signed_flow_60s"] = 0.0
        out["whale_yes_minus_no_60s"] = 0.0

    if is_whale_300.any():
        out["whale_signed_flow_300s"] = float(np.sum(sc_300[is_whale_300] * yp_300[is_whale_300]))
    else:
        out["whale_signed_flow_300s"] = 0.0

    # time_since_last_whale: scan backward through entire history if needed
    last_whale_ts = None
    if is_whale_300.any():
        idx = np.where(is_whale_300)[0][-1]
        last_whale_ts = trades_300["ts"].iloc[idx]
    if last_whale_ts is None:
        out["time_since_last_whale"] = float("nan")
    else:
        out["time_since_last_whale"] = float((sig_ts - pd.Timestamp(last_whale_ts)).total_seconds())

    # largest_recent_60s: biggest count in last 60s (x $1 per contract approximation)
    if len(counts_60) > 0:
        out["largest_recent_60s"] = float(counts_60.max())
    else:
        out["largest_recent_60s"] = 0.0

    # whale_intensity: z-score of last-60s mean trade size vs last-300s baseline
    if len(counts_60) > 0 and len(counts_300) >= 30:
        mean_60 = counts_60.mean()
        mean_300 = counts_300.mean()
        std_300 = counts_300.std(ddof=1)
        if std_300 > 0:
            out["whale_intensity"] = float((mean_60 - mean_300) / std_300)
        else:
            out["whale_intensity"] = 0.0

    return out


CROSS_VENUE_FEATURE_COLS = [
    "binance_us_ret_60s",
    "binance_us_ret_120s",
    "binance_us_ret_300s",
    "cv_divergence_60s",
    "cv_divergence_120s",
    "cv_divergence_300s",
    "cv_price_ratio",
    "cv_minutes_since_bnc",
]


def preload_binance_us_klines(base: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Load all Binance.US 1-min klines into sorted (ts_ns, close_price) arrays.

    Returns (ts_ns_array, close_price_array), both sorted ascending by ts.
    Or None if no data found.
    """
    files = sorted(base.glob("*/*.parquet"))
    if not files:
        return None
    frames = []
    for f in files:
        try:
            d = pd.read_parquet(f, columns=["ts", "close"])
            frames.append(d)
        except Exception:
            continue
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values("ts").reset_index(drop=True)
    ts_ns = pd.DatetimeIndex(df["ts"]).asi8
    closes = df["close"].to_numpy(dtype=float)
    return ts_ns, closes


def lookup_binance_us_close(
    bnc_ts_ns: np.ndarray, bnc_closes: np.ndarray, target_ns: int
) -> tuple[float, int] | None:
    """Most recent Binance.US close at or before target_ns.
    Returns (close_price, age_ns) or None if no kline at/before target."""
    pos = int(np.searchsorted(bnc_ts_ns, target_ns, side="right")) - 1
    if pos < 0:
        return None
    return float(bnc_closes[pos]), int(target_ns - bnc_ts_ns[pos])


def compute_cross_venue_features(
    bnc_ts_ns: np.ndarray,
    bnc_closes: np.ndarray,
    coinbase_ret_60s: float,
    coinbase_ret_120s: float,
    coinbase_ret_300s: float,
    coinbase_price_at_signal: float,
    signal_ts: pd.Timestamp,
) -> dict:
    """Compute the 8 cross-venue features for one trade.

    NaN-imputed where Binance.US kline at signal_ts isn't available.
    """
    NS_PER_S = 1_000_000_000
    NS_PER_MIN = 60 * NS_PER_S
    signal_ns = pd.Timestamp(signal_ts).value

    nan_result = {col: float("nan") for col in CROSS_VENUE_FEATURE_COLS}
    if bnc_ts_ns is None or len(bnc_ts_ns) == 0:
        return nan_result

    cur = lookup_binance_us_close(bnc_ts_ns, bnc_closes, signal_ns)
    if cur is None:
        return nan_result
    cur_close, cur_age_ns = cur
    if cur_close <= 0:
        return nan_result

    out = dict(nan_result)
    out["cv_minutes_since_bnc"] = cur_age_ns / NS_PER_MIN

    # Compute Binance.US returns over the same windows as Coinbase
    horizons_s = [60, 120, 300]
    bnc_rets = {}
    for h in horizons_s:
        prev = lookup_binance_us_close(bnc_ts_ns, bnc_closes, signal_ns - h * NS_PER_S)
        if prev is None:
            bnc_rets[h] = float("nan")
        else:
            prev_close, _ = prev
            if prev_close <= 0:
                bnc_rets[h] = float("nan")
            else:
                bnc_rets[h] = float(np.log(cur_close / prev_close))

    out["binance_us_ret_60s"] = bnc_rets[60]
    out["binance_us_ret_120s"] = bnc_rets[120]
    out["binance_us_ret_300s"] = bnc_rets[300]

    # Cross-venue divergence: Coinbase return minus Binance.US return
    if not np.isnan(coinbase_ret_60s) and not np.isnan(bnc_rets[60]):
        out["cv_divergence_60s"] = coinbase_ret_60s - bnc_rets[60]
    if not np.isnan(coinbase_ret_120s) and not np.isnan(bnc_rets[120]):
        out["cv_divergence_120s"] = coinbase_ret_120s - bnc_rets[120]
    if not np.isnan(coinbase_ret_300s) and not np.isnan(bnc_rets[300]):
        out["cv_divergence_300s"] = coinbase_ret_300s - bnc_rets[300]

    # Price ratio Coinbase / Binance.US (typically ~1.0, deviates by stablecoin
    # premium and live divergence)
    if coinbase_price_at_signal > 0 and cur_close > 0:
        out["cv_price_ratio"] = coinbase_price_at_signal / cur_close

    return out


CROSS_ASSET_FEATURE_COLS = [
    "btc_ret_30s",
    "btc_ret_60s",
    "btc_ret_120s",
    "btc_ret_300s",
    "kalshi_chg_30s",
    "kalshi_chg_60s",
    "btc_kalshi_gap_30s",
    "btc_kalshi_gap_60s",
]


def lookup_btc_price_at(tick_ts_ns: np.ndarray, tick_prices: np.ndarray, target_ts_ns: int) -> float:
    """Most recent BTC tick price at or before target_ts_ns. NaN if none."""
    pos = int(np.searchsorted(tick_ts_ns, target_ts_ns, side="right")) - 1
    if pos < 0:
        return float("nan")
    return float(tick_prices[pos])


def lookup_kalshi_yes_at(market_trades_df: pd.DataFrame, target_ts: pd.Timestamp) -> int | None:
    """Most recent yes_price for this market at or before target_ts."""
    if market_trades_df is None or market_trades_df.empty:
        return None
    pos = int(market_trades_df["ts"].searchsorted(target_ts, side="right")) - 1
    if pos < 0:
        return None
    return int(market_trades_df["yes_price"].iloc[pos])


def compute_cross_asset_features(
    tick_ts_ns: np.ndarray,
    tick_prices: np.ndarray,
    market_trades_df: pd.DataFrame,
    signal_ts: pd.Timestamp,
    entry_yes: int,
) -> dict:
    """Compute the 8 cross-asset features for one trade.

    Returns dict with all CROSS_ASSET_FEATURE_COLS keys; NaN where lookback
    timestamps fall outside our data window.
    """
    NS_PER_S = 1_000_000_000
    signal_ns = pd.Timestamp(signal_ts).value
    cur_btc = lookup_btc_price_at(tick_ts_ns, tick_prices, signal_ns)

    horizons_s = [30, 60, 120, 300]
    btc_rets = {}
    for h in horizons_s:
        prev_btc = lookup_btc_price_at(tick_ts_ns, tick_prices, signal_ns - h * NS_PER_S)
        if np.isnan(prev_btc) or prev_btc <= 0 or np.isnan(cur_btc) or cur_btc <= 0:
            btc_rets[h] = float("nan")
        else:
            btc_rets[h] = float(np.log(cur_btc / prev_btc))

    kalshi_horizons_s = [30, 60]
    kalshi_chgs = {}
    for h in kalshi_horizons_s:
        prev_yes = lookup_kalshi_yes_at(market_trades_df, signal_ts - pd.Timedelta(seconds=h))
        if prev_yes is None:
            kalshi_chgs[h] = float("nan")
        else:
            kalshi_chgs[h] = float(entry_yes - prev_yes)

    # gap = (BTC's move expressed as cents-equivalent) - (Kalshi's actual cent move)
    # btc_ret in log space; multiply by 100 as a rough magnitude proxy
    gap_30 = (
        btc_rets[30] * 100 - kalshi_chgs[30]
        if not (np.isnan(btc_rets[30]) or np.isnan(kalshi_chgs[30]))
        else float("nan")
    )
    gap_60 = (
        btc_rets[60] * 100 - kalshi_chgs[60]
        if not (np.isnan(btc_rets[60]) or np.isnan(kalshi_chgs[60]))
        else float("nan")
    )

    return {
        "btc_ret_30s": btc_rets[30],
        "btc_ret_60s": btc_rets[60],
        "btc_ret_120s": btc_rets[120],
        "btc_ret_300s": btc_rets[300],
        "kalshi_chg_30s": kalshi_chgs[30],
        "kalshi_chg_60s": kalshi_chgs[60],
        "btc_kalshi_gap_30s": gap_30,
        "btc_kalshi_gap_60s": gap_60,
    }


# --- Triple-barrier exit (handles both YES and NO bets) -------------------

@dataclass(frozen=True)
class TBConfig:
    """Triple-barrier config with VOLATILITY-SCALED barriers (AFML Ch3).

    Barriers are k_sigma multiples of recent realized volatility, computed from
    the trailing `sigma_lookback` Kalshi trades on this market. Auto-adapts:
    when BTC is calm, barriers tighten; when volatile, they widen.

    AFML's actual recommendation - superior to fixed-cent barriers for
    multi-regime backtests because TP/SL hit rates depend on noise, not just
    real signal.
    """
    tp_k_sigma: float        # TP barrier = tp_k_sigma x sigma_local (in cents)
    sl_k_sigma: float        # SL barrier = sl_k_sigma x sigma_local (in cents)
    time_cap_min: float      # exit at this many minutes after entry (regardless)
    fee_cents: float = 3.0   # per-trade fee in cents (model assumption; real ~ 1.75c at p=0.5)
    sigma_lookback: int = 30 # # of trailing trades for sigma_local computation
    sigma_min_floor: float = 0.5  # don't allow sigma_local below this (avoids div-by-zero edge cases)


@dataclass(frozen=True)
class TBOutcome:
    exit_reason: str         # "tp" | "sl" | "time" | "settle"
    pnl_net: float           # cents per contract after fees
    holding_min: float


def _bet_value(side: str, current_yes_price: float) -> float:
    """Mark-to-market value (cents) of one contract held on `side` at current YES price.

    NO contract: value = 100 - yes_price (settles to 100 if NO wins, 0 if YES wins)
    YES contract: value = yes_price (settles to 100 if YES wins, 0 if NO wins)
    """
    return 100.0 - current_yes_price if side == "no" else current_yes_price


def simulate_tb_exit(
    market_trades_df: pd.DataFrame,
    side: str,                       # "no" or "yes"
    entry_ts: pd.Timestamp,
    entry_yes_price: float,
    contract_close_ts: pd.Timestamp,
    yes_won_at_settlement: bool,
    config: TBConfig,
) -> TBOutcome:
    """Walk forward through trades from entry; exit on TP/SL/time/settlement."""
    entry_value = _bet_value(side, entry_yes_price)
    time_cap_ts = entry_ts + pd.Timedelta(minutes=config.time_cap_min)
    cutoff_ts = min(time_cap_ts, contract_close_ts)

    # Trades strictly after entry, up to whichever cutoff comes first
    subsequent = market_trades_df[
        (market_trades_df["ts"] > entry_ts) & (market_trades_df["ts"] <= cutoff_ts)
    ]

    # NOTE: simulate_tb_exit is the slower iterrows-based version; the actual
    # strategy sweep uses precompute_tb_outcomes (numpy-vectorized). This
    # function kept for any single-row debugging. v11: vol-scaled barriers.
    sigma_lb = getattr(config, "sigma_lookback", 30)
    sigma_floor = getattr(config, "sigma_min_floor", 0.5)
    pre_entry = market_trades_df[market_trades_df["ts"] < entry_ts].tail(sigma_lb)
    if len(pre_entry) >= 2:
        sigma_local = max(float(np.std(np.diff(pre_entry["yes_price"].to_numpy()), ddof=1)), sigma_floor)
    else:
        sigma_local = sigma_floor
    tp_threshold = config.tp_k_sigma * sigma_local
    sl_threshold = config.sl_k_sigma * sigma_local

    last_seen_yes = entry_yes_price
    last_seen_ts = entry_ts
    for ts, yes_price in zip(subsequent["ts"].to_numpy(), subsequent["yes_price"].to_numpy()):
        last_seen_yes = float(yes_price)
        last_seen_ts = pd.Timestamp(ts).tz_localize("UTC") if pd.Timestamp(ts).tzinfo is None else pd.Timestamp(ts)
        cur_value = _bet_value(side, last_seen_yes)
        pnl = cur_value - entry_value  # gross per contract, no fees
        if pnl >= tp_threshold:
            holding = (last_seen_ts - entry_ts).total_seconds() / 60.0
            return TBOutcome(
                exit_reason="tp",
                pnl_net=pnl - 2 * config.fee_cents,  # entry + exit fee
                holding_min=holding,
            )
        if pnl <= -sl_threshold:
            holding = (last_seen_ts - entry_ts).total_seconds() / 60.0
            return TBOutcome(
                exit_reason="sl",
                pnl_net=pnl - 2 * config.fee_cents,
                holding_min=holding,
            )

    # If we got here, neither TP nor SL hit before our cutoff. Two cases:
    #   (a) cutoff_ts == time_cap_ts (time barrier hit before settlement)
    #       -> exit at last seen price. Pay 2 fees (entry + exit).
    #   (b) cutoff_ts == contract_close_ts (held to settlement)
    #       -> contract pays $1 to winning side, $0 to loser. Pay 1 fee (entry only).
    if time_cap_ts < contract_close_ts:
        # Time barrier: exit at last seen mark
        cur_value = _bet_value(side, last_seen_yes)
        pnl = cur_value - entry_value
        holding = (cutoff_ts - entry_ts).total_seconds() / 60.0
        return TBOutcome(
            exit_reason="time",
            pnl_net=pnl - 2 * config.fee_cents,
            holding_min=holding,
        )

    # Settlement: payoff is full $1 to winning side
    if side == "no":
        settle_value = 0.0 if yes_won_at_settlement else 100.0
    else:  # side == "yes"
        settle_value = 100.0 if yes_won_at_settlement else 0.0
    pnl = settle_value - entry_value
    holding = (contract_close_ts - entry_ts).total_seconds() / 60.0
    return TBOutcome(
        exit_reason="settle",
        pnl_net=pnl - config.fee_cents,
        holding_min=holding,
    )


# --- Dataset assembly ------------------------------------------------------

def parse_close_ts_from_ticker(ticker: str) -> pd.Timestamp | None:
    """Reverse of construct_ticker - extract UTC close_ts from a KXBTC15M ticker.

    Format: KXBTC15M-{YY}{MMM}{DD}{HHMM_ET}-{MM_ET}, e.g. KXBTC15M-26MAY011945-45
    The {HHMM_ET} part is in America/New_York time; we convert back to UTC.

    Returns ns-precision Timestamp. Python datetime objects are us precision
    natively; if we leave that as us, downstream `.asi8` calls give us-since-
    epoch instead of ns-since-epoch, causing a 1000x scale mismatch in time
    arithmetic against the ns-precision Coinbase tick timestamps. Bug found
    via debug_precompute.py.
    """
    try:
        body = ticker.split("-")[1]   # 26MAY011945
        yy = "20" + body[:2]
        mmm = body[2:5]
        dd = body[5:7]
        hh = body[7:9]
        mm = body[9:11]
        # Construct an ET-naive datetime, then localize to ET, then convert to UTC.
        from datetime import datetime
        et_dt = datetime.strptime(f"{yy}{mmm}{dd}{hh}{mm}", "%Y%b%d%H%M")
        et_aware = et_dt.replace(tzinfo=ET)
        ts = pd.Timestamp(et_aware).tz_convert("UTC")
        # Force ns precision so downstream asi8 returns nanoseconds, matching
        # the precision of Coinbase tick timestamps and Kalshi trade timestamps.
        if hasattr(ts, "as_unit"):
            ts = ts.as_unit("ns")
        return ts
    except Exception:
        return None


def build_dataset(hours: int, max_trades_per_contract: int) -> tuple[pd.DataFrame, dict]:
    """v2: iterate over each KALSHI TRADE within a contract's life (not BTC bars).

    For every trade in every contract:
      - features come from the most recent BTC dollar bar at or before the trade ts
      - minutes_to_settlement = (contract_close - trade_ts) in minutes
      - entry_yes = the trade's own yes_price (the market price at that moment)
      - market_implied_P_no = (100 - entry_yes) / 100
      - label = int(not yes_won)

    This gives us much higher monitoring resolution than v1's "every BTC bar"
    (Kalshi markets have many trades per minute), capturing fleeting mispricings
    that the bar-frequency monitoring would miss.

    `max_trades_per_contract` caps how many monitoring rows each contract
    contributes - purely a memory/speed control. Setting it high (10000+) uses
    every trade; lower values uniformly subsample.
    """
    console.print(f"[bold]Loading data + features over {hours}h...[/]")
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=hours)
    store = TickStore(Path("data"), exchange="coinbase", product="BTC-USD")
    ticks = store.read_range(start, end).sort_values("ts").reset_index(drop=True)
    console.print(f"  {len(ticks):,} ticks")

    # v5: keep tick ts/price arrays for fast cross-asset lookups
    tick_ts_ns = pd.DatetimeIndex(pd.to_datetime(ticks["ts"], utc=True)).asi8
    tick_prices = ticks["price"].to_numpy(dtype=float)

    # v9: load Binance.US 1-min klines for cross-venue features
    bnc_data = preload_binance_us_klines(Path("data/binance/BTCUSDT_klines_1s"))
    if bnc_data is not None:
        bnc_ts_ns, bnc_closes = bnc_data
        console.print(
            f"  Binance.US klines loaded: {len(bnc_ts_ns):,} 1-min bars  "
            f"({pd.Timestamp(bnc_ts_ns[0]).tz_localize('UTC')} -> "
            f"{pd.Timestamp(bnc_ts_ns[-1]).tz_localize('UTC')})"
        )
    else:
        bnc_ts_ns, bnc_closes = np.array([], dtype="int64"), np.array([], dtype=float)
        console.print(f"  [yellow]No Binance.US klines found - cv features will be NaN.[/]")

    bars = dollar_bars(ticks, 50_000)
    bars_sorted = bars.sort_values("close_ts").reset_index(drop=True)
    bar_close_ts = pd.to_datetime(bars_sorted["close_ts"], utc=True)
    # Use DatetimeIndex.asi8 to get int64 ns since epoch (works for tz-aware,
    # avoids the deprecated Series.view() that pandas removed)
    bar_close_ns = pd.DatetimeIndex(bar_close_ts).asi8
    console.print(f"  {len(bars_sorted):,} dollar bars")

    # v11: fractional differentiation of BTC dollar-bar close prices
    # at d=0.4 (memoryful but stationary). This becomes a new feature.
    from src.features.fractional_diff import fractional_diff
    console.print(f"  computing fractional diff (d=0.4) of BTC bar close...")
    bar_close_prices = pd.Series(bars_sorted["close"].to_numpy(dtype=float))
    bar_fd_series = fractional_diff(bar_close_prices, d=0.4, threshold=1e-4)
    bar_fd_array = bar_fd_series.to_numpy()
    console.print(
        f"  fracdiff: {(~np.isnan(bar_fd_array)).sum():,} valid values "
        f"(window size {len(bar_fd_array) - (~np.isnan(bar_fd_array)).sum()} bars NaN at start)"
    )

    # v11: CUSUM event timestamps on BTC log-returns. AFML Ch2 - fires
    # only when cumulative BTC drift since last reset crosses threshold.
    # We use them as a feature (seconds since most recent CUSUM event)
    # rather than as a sample filter - non-destructive and lets the model
    # learn whether proximity to regime-change events matters.
    from src.features.cusum import cusum_filter
    console.print(f"  computing CUSUM event timestamps on BTC bars...")
    bar_close_indexed = pd.Series(
        bars_sorted["close"].to_numpy(dtype=float),
        index=bar_close_ts,
    ).clip(lower=1.0)
    log_returns = np.log(bar_close_indexed).diff().dropna()
    cusum_threshold = float(2.0 * log_returns.std())  # ~2 standard deviations
    cusum_events_ts = cusum_filter(bar_close_indexed, h=cusum_threshold)
    console.print(
        f"  CUSUM events: {len(cusum_events_ts):,} total "
        f"(threshold h={cusum_threshold:.5f}, ~2x realized vol)"
    )
    cusum_events_ns = pd.DatetimeIndex(cusum_events_ts).asi8 if len(cusum_events_ts) > 0 else np.array([], dtype="int64")

    regime_df = compute_regime_features(bars_sorted)
    console.print(f"  regime features computed")

    candles_by_market = load_kalshi_candles(Path("data/kalshi/candles"))
    console.print(f"  {len(candles_by_market):,} markets in candles")

    console.print(f"  pre-loading per-market trade data...")
    market_trades = preload_market_trades(Path("data/kalshi/trades"))
    console.print(f"  {len(market_trades):,} markets with trade data")

    # v7: load orderbook but do NOT filter by coverage. OB features become
    # optional (NaN-imputed where no snapshot exists). LightGBM handles NaN natively.
    console.print(f"  pre-loading orderbook snapshots...")
    orderbook = preload_orderbook_snapshots(Path("data/kalshi/orderbook"))
    if orderbook:
        all_snap_ts = pd.concat([df["ts"] for df in orderbook.values()], ignore_index=True)
        ob_start = all_snap_ts.min()
        ob_end = all_snap_ts.max()
        console.print(
            f"  {len(orderbook):,} markets in orderbook;  coverage window: "
            f"{ob_start} -> {ob_end}  ({(ob_end - ob_start).total_seconds() / 3600:.1f} hours)"
        )
        console.print(
            f"  [dim]OB features will be NaN-imputed for rows outside this window "
            f"(LightGBM handles NaN natively).[/]"
        )
    else:
        console.print(f"  [yellow]No OB data found - all OB features will be NaN.[/]")

    # v12: precompute sorted (close_ts_ns, yes_won) for all markets so we can
    # compute settlement_bias_50 and current_streak per row in O(log N).
    settlement_pairs = []
    for ticker_, mc_ in candles_by_market.items():
        yw_ = get_yes_won(mc_)
        if yw_ is None:
            continue
        ct_ = parse_close_ts_from_ticker(ticker_)
        if ct_ is None:
            continue
        settlement_pairs.append((pd.Timestamp(ct_).value, bool(yw_)))
    settlement_pairs.sort(key=lambda x: x[0])
    settlement_ts_ns = np.array([p[0] for p in settlement_pairs], dtype=np.int64)
    settlement_won = np.array([p[1] for p in settlement_pairs], dtype=bool)
    console.print(f"  v12: built settlement history with {len(settlement_pairs):,} prior outcomes for bias features")

    console.print(f"  walking trades per contract + assembling rows (full 30-day dataset)...")
    rows = []
    skipped = {
        "no_outcome": 0, "no_trades": 0, "no_close_ts": 0, "no_features": 0,
        "ob_imputed": 0,
    }

    for ticker, mc in candles_by_market.items():
        yes_won = get_yes_won(mc)
        if yes_won is None:
            skipped["no_outcome"] += 1
            continue
        td = market_trades.get(ticker)
        if td is None or td.empty:
            skipped["no_trades"] += 1
            continue
        contract_close_ts = parse_close_ts_from_ticker(ticker)
        if contract_close_ts is None:
            skipped["no_close_ts"] += 1
            continue
        contract_open_ts = contract_close_ts - pd.Timedelta(minutes=15)

        # v7: do NOT filter by OB coverage. Process every contract; OB
        # features will be NaN-imputed where snapshots aren't available.

        # Trades within this contract's open life (cut off the last 30s - too late
        # to enter a meaningful trade then).
        in_life_mask = (
            (td["ts"] >= contract_open_ts)
            & (td["ts"] <= contract_close_ts - pd.Timedelta(seconds=30))
        )
        in_life = td.loc[in_life_mask].reset_index(drop=True)
        if in_life.empty:
            continue

        # Optional uniform downsample if a contract has too many trades
        if len(in_life) > max_trades_per_contract:
            step = max(1, len(in_life) // max_trades_per_contract)
            in_life = in_life.iloc[::step].reset_index(drop=True)

        # Vectorized lookup: find most recent bar idx for every trade ts at once
        trade_ns = pd.DatetimeIndex(pd.to_datetime(in_life["ts"], utc=True)).asi8
        bar_idx = np.searchsorted(bar_close_ns, trade_ns, side="right") - 1

        for k in range(len(in_life)):
            i = int(bar_idx[k])
            if i < 60 or i >= len(bars_sorted):
                continue
            trade_ts = pd.Timestamp(in_life["ts"].iloc[k])
            if trade_ts.tzinfo is None:
                trade_ts = trade_ts.tz_localize("UTC")
            entry_yes = int(in_life["yes_price"].iloc[k])

            feat = extract_features(bars_sorted, i, primary_signal=1)
            if feat is None:
                skipped["no_features"] += 1
                continue
            regime_feat = regime_df.iloc[i].to_dict()

            # v5: cross-asset latency-arb features
            cross_feat = compute_cross_asset_features(
                tick_ts_ns, tick_prices, in_life, trade_ts, entry_yes
            )

            # v7: orderbook snapshot lookup with NaN fallback
            snap = lookup_orderbook_snapshot(orderbook, ticker, trade_ts)
            if snap is None:
                ob_feat = {col: float("nan") for col in ORDERBOOK_FEATURE_COLS}
                skipped["ob_imputed"] += 1
            else:
                ob_feat = compute_orderbook_features(snap, trade_ts)

            # v9: cross-venue divergence features (Coinbase vs Binance.US).
            # Look up Coinbase price at signal_ts for the price-ratio feature.
            sig_ns = pd.Timestamp(trade_ts).value
            cb_pos = int(np.searchsorted(tick_ts_ns, sig_ns, side="right")) - 1
            cb_price = float(tick_prices[cb_pos]) if cb_pos >= 0 else float("nan")
            cv_feat = compute_cross_venue_features(
                bnc_ts_ns, bnc_closes,
                coinbase_ret_60s=cross_feat["btc_ret_60s"],
                coinbase_ret_120s=cross_feat["btc_ret_120s"],
                coinbase_ret_300s=cross_feat["btc_ret_300s"],
                coinbase_price_at_signal=cb_price,
                signal_ts=trade_ts,
            )

            # v10: whale-detection features. Compute per-market percentile
            # threshold (95th percentile of trailing trade counts) then count/
            # sum/aggregate whale activity in last 60s/300s.
            whale_threshold = compute_whale_threshold(td, trade_ts)
            whale_feat = compute_whale_features(td, trade_ts, whale_threshold)

            # v12: structural features (bs_d1, settlement bias, signed-vol z-score)
            structural_feat = compute_structural_features(
                trade_ts=trade_ts,
                contract_open_ts=contract_open_ts,
                contract_close_ts=contract_close_ts,
                bars_sorted=bars_sorted,
                bar_close_ns=bar_close_ns,
                sigma_per_bar_pct=feat.vol_30,
                market_td=td,
                settlement_ts_ns=settlement_ts_ns,
                settlement_won=settlement_won,
            )

            minutes_to_settlement = float(
                (contract_close_ts - trade_ts).total_seconds() / 60.0
            )

            # v11: fractional differentiation feature at this bar
            btc_fd_d04 = float(bar_fd_array[i]) if i < len(bar_fd_array) else float("nan")

            # v11: seconds-since-most-recent-CUSUM-event (Ch5 sample selection
            # repurposed as a feature). Tells the model how close we are to a
            # regime-change moment.
            sig_ns = pd.Timestamp(trade_ts).value
            if len(cusum_events_ns) > 0:
                pos_cusum = int(np.searchsorted(cusum_events_ns, sig_ns, side="right")) - 1
                if pos_cusum >= 0:
                    secs_since_cusum = float((sig_ns - cusum_events_ns[pos_cusum]) / 1e9)
                else:
                    secs_since_cusum = float("nan")
            else:
                secs_since_cusum = float("nan")

            rows.append({
                "ret_1": feat.ret_1, "ret_3": feat.ret_3, "ret_5": feat.ret_5, "ret_10": feat.ret_10,
                "vol_10": feat.vol_10, "vol_30": feat.vol_30,
                "z_10": feat.z_10, "z_30": feat.z_30, "z_60": feat.z_60,
                "volume_ratio_10": feat.volume_ratio_10,
                "hour_sin": feat.hour_sin, "hour_cos": feat.hour_cos,
                **{c: regime_feat[c] for c in REGIME_FEATURE_COLS},
                "minutes_to_settlement": minutes_to_settlement,
                "btc_fd_d04": btc_fd_d04,                    # v11 (frac diff)
                "secs_since_btc_cusum": secs_since_cusum,    # v11 (CUSUM)
                **cross_feat,    # 8 cross-asset latency-arb features (v5)
                **ob_feat,       # 8 orderbook features (v7)
                **cv_feat,       # 8 cross-venue divergence features (v9)
                **whale_feat,    # 8 v10 whale-detection features
                **structural_feat,  # 8 v12 structural features (bs_d1 + settlement bias + signed-vol z)
                "signal_ts": trade_ts,
                "market_ticker": ticker,
                "market_close_ts": contract_close_ts,
                "entry_yes": entry_yes,
                "market_implied_P_no": (100.0 - entry_yes) / 100.0,
                "yes_won": yes_won,
                "label_no_wins": int(not yes_won),
            })

    n_total = len(rows)
    n_with_ob = n_total - skipped['ob_imputed']
    console.print(
        f"  built {n_total:,} rows ({n_with_ob:,} with real OB features, "
        f"{skipped['ob_imputed']:,} NaN-imputed)\n"
        f"  skipped: {skipped['no_outcome']:,} no-outcome, "
        f"{skipped['no_trades']:,} no-trades, {skipped['no_close_ts']:,} bad-ticker, "
        f"{skipped['no_features']:,} no-features"
    )
    return pd.DataFrame(rows), market_trades


# --- Train + evaluate ------------------------------------------------------

# Forward declaration of v12 structural feature column names (full def + helper
# function appear later in the file alongside compute_structural_features).
STRUCTURAL_FEATURE_COLS = [
    "bs_d1",
    "bs_d1_abs",
    "pct_move_since_open",
    "secs_remaining",
    "settlement_bias_50",
    "current_streak_signed",
    "signed_vol_z_60s",
    "signed_vol_60s_raw",
]

FEATURE_COLS = (
    [
        "ret_1", "ret_3", "ret_5", "ret_10",
        "vol_10", "vol_30",
        "z_10", "z_30", "z_60",
        "volume_ratio_10",
        "hour_sin", "hour_cos",
    ]
    + REGIME_FEATURE_COLS
    + ["minutes_to_settlement", "btc_fd_d04", "secs_since_btc_cusum"]   # v11 (Ch5)
    + CROSS_ASSET_FEATURE_COLS   # 8 cross-asset latency-arb features (v5)
    + ORDERBOOK_FEATURE_COLS     # 8 Kalshi orderbook microstructure features (v6/v7)
    + CROSS_VENUE_FEATURE_COLS   # 8 cross-venue divergence features (v9, Coinbase vs Binance.US)
    + WHALE_FEATURE_COLS         # 8 v10 whale-detection features on Kalshi trades
    + STRUCTURAL_FEATURE_COLS    # 8 v12 structural features (bs_d1 + settlement bias + signed-vol z)
)


def compute_sample_weights(df: pd.DataFrame) -> np.ndarray:
    """AFML Ch4 sample uniqueness weights based on contract membership.

    Every row in the same contract shares the same outcome (yes_won), so they
    are NOT iid - they're effectively one label seen many times. We weight each
    row by 1/(rows-in-its-contract) so that each contract contributes equal
    total weight (= 1) regardless of trade volume.

    Then rescale so mean weight = 1 across the dataset, preserving the raw
    sample size N for downstream code that uses sample_weight as a multiplier
    (LightGBM hyperparameters like min_child_samples scale with effective N,
    so we want weights to mean-1 rather than tiny fractions).

    Result: a contract with 5,000 trades sees each of its 5,000 rows weighted
    at 1/5000 * (mean_factor). A contract with 100 trades sees each row at
    1/100 * (mean_factor). The model treats the dataset as ~2,200 iid contracts
    instead of 11M correlated rows.
    """
    contract_counts = df.groupby("market_ticker").size()
    raw = (1.0 / df["market_ticker"].map(contract_counts)).to_numpy(dtype=float)
    # Rescale so mean weight = 1 across the dataset
    return raw * (len(raw) / raw.sum())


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


# ============================================================================
# v12: Four new structural features
# ============================================================================
#
# CONTRACT STRUCTURE: KXBTC15M is a single binary per 15-min bucket. yes_won
# is determined by yes_close >= 50, with strike implicit at the BTC price at
# market_open_ts (= close_ts - 15min). This means the binary is essentially
# directional: "Will BTC be higher 15 min from now than it was at open?"
#
# The four new features address structural gaps in v11's feature set:
#
# 1. bs_d1 - Black-Scholes-like d1 for the implicit binary. Captures
#    "how many vol-units away from the open price are we, time-adjusted?"
#    Should be the single most predictive structural feature.
#      bs_d1 = log(BTC_now / BTC_at_open) / (sigma * sqrt(time_remaining))
#
# 2. pct_move_since_open - raw directional displacement from market open.
#    Less normalized than bs_d1 but more interpretable; lets tree splits
#    cleanly partition by amount-of-move.
#
# 3. settlement_bias_50 / current_streak - % of last 50 markets that
#    settled YES, plus the signed length of the current consecutive-same
#    streak. Captures regime/clustering effects orthogonal to BTC features.
#
# 4. signed_vol_z_60s - z-score of last-60s Kalshi taker-signed volume vs
#    a longer trailing baseline. Captures aggressive directional flow that
#    isn't extreme enough to register in whale features.
#
# vol_of_vol_15 was considered but skipped - the dollar-bar grid makes
# clean rolling-vol-of-vol awkward, and vol_regime already partially covers
# this dimension.
# ============================================================================


# STRUCTURAL_FEATURE_COLS forward-declared earlier (above FEATURE_COLS) so it's
# defined before module-level FEATURE_COLS uses it.


def compute_structural_features(
    *,
    trade_ts: pd.Timestamp,
    contract_open_ts: pd.Timestamp,
    contract_close_ts: pd.Timestamp,
    bars_sorted: pd.DataFrame,
    bar_close_ns: np.ndarray,
    sigma_per_bar_pct: float,        # vol_30 from extract_features (per-bar realized vol of returns)
    market_td: pd.DataFrame,         # this market's trade history (must have ts, signed_count)
    settlement_ts_ns: np.ndarray,    # sorted ns timestamps of all market_close_ts
    settlement_won: np.ndarray,      # parallel to settlement_ts_ns; bool yes_won
) -> dict:
    """Compute the four v12 structural features at a given trade ts.

    Returns dict with keys matching STRUCTURAL_FEATURE_COLS.  Any input that
    isn't computable becomes NaN (LightGBM handles NaN natively).
    """
    out = {col: float("nan") for col in STRUCTURAL_FEATURE_COLS}

    # --- bs_d1 + pct_move_since_open ---
    sig_ns = pd.Timestamp(trade_ts).value
    open_ns = pd.Timestamp(contract_open_ts).value
    open_bar_idx = int(np.searchsorted(bar_close_ns, open_ns, side="right")) - 1
    sig_bar_idx = int(np.searchsorted(bar_close_ns, sig_ns, side="right")) - 1
    if 0 <= open_bar_idx < len(bars_sorted) and 0 <= sig_bar_idx < len(bars_sorted):
        try:
            btc_at_open = float(bars_sorted["close"].iloc[open_bar_idx])
            btc_now = float(bars_sorted["close"].iloc[sig_bar_idx])
        except Exception:
            btc_at_open = btc_now = float("nan")
        if btc_at_open > 0 and btc_now > 0:
            log_dist = float(np.log(btc_now / btc_at_open))
            secs_remaining = max(1.0, (contract_close_ts - trade_ts).total_seconds())
            out["pct_move_since_open"] = (btc_now / btc_at_open - 1.0)
            out["secs_remaining"] = secs_remaining
            # sigma_per_bar_pct is the std of recent log-returns per bar; treat 1 bar
            # as ~1 minute average for scaling purposes (dollar bars are ~1min on average
            # at $100k turnover at typical BTC volatility). bs_d1 = log_dist / (sigma * sqrt(t/dt_bar)).
            if (
                isinstance(sigma_per_bar_pct, (int, float))
                and not np.isnan(sigma_per_bar_pct)
                and sigma_per_bar_pct > 0
            ):
                # Scale sigma to the remaining horizon (assume bar ~ 60 sec)
                sigma_total = float(sigma_per_bar_pct) * float(np.sqrt(secs_remaining / 60.0))
                if sigma_total > 0:
                    bs_d1 = log_dist / sigma_total
                    out["bs_d1"] = bs_d1
                    out["bs_d1_abs"] = abs(bs_d1)

    # --- settlement_bias_50 + current_streak_signed ---
    if len(settlement_ts_ns) > 0:
        # All settlements that closed BEFORE this signal - strict less-than to avoid
        # info leakage from contemporaneous markets (multiple markets at same close_ts
        # would all see each other otherwise).
        pos = int(np.searchsorted(settlement_ts_ns, sig_ns, side="left"))
        if pos >= 50:
            recent = settlement_won[pos - 50:pos]
            out["settlement_bias_50"] = float(np.mean(recent))
            # streak length at the end (signed: + if YES, - if NO)
            last_val = bool(recent[-1])
            streak = 1
            for v in recent[-2::-1]:
                if bool(v) == last_val:
                    streak += 1
                else:
                    break
            out["current_streak_signed"] = float(streak if last_val else -streak)

    # --- signed_vol_z_60s + signed_vol_60s_raw ---
    if "signed_count" in market_td.columns and len(market_td) >= 30:
        td_ts_ns = pd.DatetimeIndex(pd.to_datetime(market_td["ts"], utc=True)).asi8
        window_60_start = sig_ns - 60_000_000_000      # 60s
        window_baseline_start = sig_ns - 1_800_000_000_000   # 30 min
        idx_60_start = int(np.searchsorted(td_ts_ns, window_60_start, side="left"))
        idx_baseline_start = int(np.searchsorted(td_ts_ns, window_baseline_start, side="left"))
        idx_now = int(np.searchsorted(td_ts_ns, sig_ns, side="right"))
        sc = market_td["signed_count"].to_numpy(dtype=float)
        sc_60 = sc[idx_60_start:idx_now]
        sc_baseline = sc[idx_baseline_start:idx_now]
        out["signed_vol_60s_raw"] = float(sc_60.sum()) if len(sc_60) > 0 else float("nan")
        if len(sc_baseline) >= 60 and len(sc_60) >= 5:
            mu = float(np.mean(sc_baseline))
            sd = float(np.std(sc_baseline, ddof=1))
            n_60 = len(sc_60)
            if sd > 0 and n_60 > 0:
                # z-score of trailing-60s sum vs expected sum under baseline
                expected_sum = mu * n_60
                expected_sd = sd * float(np.sqrt(n_60))
                out["signed_vol_z_60s"] = (float(sc_60.sum()) - expected_sum) / expected_sd

    return out


# ============================================================================
# v12: Real Kalshi fee model (replaces flat 3c assumption from v9-v11)
# ============================================================================
#
# Kalshi's actual per-contract trading fee structure:
#   Taker (crosses spread):   fee = 7.00% x p x (1-p) x 100c per contract
#   Maker (posts limit):      fee = 1.75% x p x (1-p) x 100c per contract
# where p = yes_price / 100 (the trade's yes-side probability in [0,1]).
# Fee is symmetric in p - same whether you bet YES or NO at price yp.
# At p=0.5: taker = 1.75c, maker = 0.4375c. Fee is highest near p=0.5 and
# approaches 0 at the boundaries. Empirically our entries (buffer 0.10) cluster
# at p~0.4 (avg p(1-p)=0.141 -> maker 0.247c, taker 0.989c), much lower than
# our old 3c flat assumption.
#
# Fee accrues per side (entry + exit). Settlement-only exits skip the exit
# fee (the contract resolves on its own, no order placed).
# ============================================================================


def compute_kalshi_fee(yes_price_cents: float, role: str) -> float:
    """Per-contract Kalshi fee in cents at the given trade price.

    role:
      "taker" - crosses the spread (fast, hits resting liquidity)
      "maker" - posts a limit and waits for someone to cross to us
      "flat3" - legacy 3c flat fee (matches v9-v11 assumption)
      "free" - zero fee (sanity check / settlement leg with no exit order)
    """
    if role == "free":
        return 0.0
    if role == "flat3":
        return 3.0
    p = max(0.0, min(1.0, yes_price_cents / 100.0))
    pp = p * (1.0 - p)
    if role == "taker":
        return 7.0 * pp        # 7% x p(1-p) x 100c == 7 x p(1-p) cents
    if role == "maker":
        return 1.75 * pp
    raise ValueError(f"unknown fee role: {role}")


def apply_fees_to_outcome(
    gross_pnl: float,
    entry_yp: float,
    exit_yp: float,
    exit_reason: str,
    fee_mode: str,
) -> float:
    """Compute net PnL given gross + fees.

    fee_mode controls execution assumption:
      "flat":   3c flat per leg (matches v9-v11 - for sanity/comparison only)
      "taker":  taker fee both legs (worst case execution)
      "maker":  maker fee both legs (best case - assumes 100% fill rate, optimistic)
      "mix":    taker entry, maker exit (realistic when entering on signal urgency
                but happy to wait at exit; settlement leg pays no exit fee)

    Settlement exits ('settle') always pay 0 exit fee - the contract resolves
    automatically, no order is placed.
    """
    if fee_mode == "flat":
        if exit_reason == "settle":
            return gross_pnl - 3.0
        return gross_pnl - 6.0

    # Determine entry vs exit role
    if fee_mode == "taker":
        entry_role, exit_role = "taker", "taker"
    elif fee_mode == "maker":
        entry_role, exit_role = "maker", "maker"
    elif fee_mode == "mix":
        entry_role, exit_role = "taker", "maker"
    else:
        raise ValueError(f"unknown fee_mode: {fee_mode}")

    entry_fee = compute_kalshi_fee(entry_yp, entry_role)
    if exit_reason == "settle":
        exit_fee = 0.0
    else:
        exit_fee = compute_kalshi_fee(exit_yp, exit_role)
    return gross_pnl - entry_fee - exit_fee


def vectorized_apply_fees(
    gross_pnl_arr: np.ndarray,
    entry_yp_arr: np.ndarray,
    exit_yp_arr: np.ndarray,
    exit_reason_arr: np.ndarray,
    fee_mode: str,
) -> np.ndarray:
    """Vectorized version of apply_fees_to_outcome - applies fees to a whole
    array of trades at once. Used in the strategy sweep (called many times)."""
    if fee_mode == "flat":
        is_settle = exit_reason_arr == "settle"
        return gross_pnl_arr - np.where(is_settle, 3.0, 6.0)

    # role per leg
    if fee_mode == "taker":
        entry_role, exit_role = "taker", "taker"
    elif fee_mode == "maker":
        entry_role, exit_role = "maker", "maker"
    elif fee_mode == "mix":
        entry_role, exit_role = "taker", "maker"
    else:
        raise ValueError(f"unknown fee_mode: {fee_mode}")

    p_entry = np.clip(entry_yp_arr / 100.0, 0.0, 1.0)
    p_exit = np.clip(exit_yp_arr / 100.0, 0.0, 1.0)
    pp_entry = p_entry * (1.0 - p_entry)
    pp_exit = p_exit * (1.0 - p_exit)

    rate_map = {"taker": 7.0, "maker": 1.75}
    entry_fee = rate_map[entry_role] * pp_entry
    exit_fee = rate_map[exit_role] * pp_exit
    # settlement exits pay no exit fee
    is_settle = exit_reason_arr == "settle"
    exit_fee = np.where(is_settle, 0.0, exit_fee)
    return gross_pnl_arr - entry_fee - exit_fee


# ============================================================================


def precompute_tb_outcomes(
    val_df: pd.DataFrame,
    market_trades: dict,
    tb_configs: list,
) -> dict:
    """Pre-compute TB outcomes for every val row x every (side, tb_config).

    v12 CHANGE: returns GROSS PnL + entry_yp + exit_yp + reason + holding so
    that fees can be applied downstream with selectable fee_mode. The old v11
    behavior (pnl_net with flat 3c fee baked in) is recoverable by passing
    fee_mode="flat" to vectorized_apply_fees.

    Done ONCE before the buffer sweep - all 18 buffer x TB-config cells then become
    cheap filters over these precomputed outcomes. Per-trade TB simulation uses
    numpy searchsorted + cumulative arrays instead of iterrows (50-100x faster).

    Returns dict: (side, tb_idx) -> (pnl_net[N], exit_reason[N], holding_min[N])
    where N = len(val_df) and entries with no valid simulation are NaN.
    """
    def to_ns(series_or_index):
        """Robust conversion of tz-aware datetime -> int64 ns since UTC epoch.
        Works regardless of underlying precision (ns/us/ms)."""
        idx = pd.DatetimeIndex(pd.to_datetime(series_or_index, utc=True))
        if hasattr(idx, "as_unit") and idx.unit != "ns":
            idx = idx.as_unit("ns")
        return idx.asi8

    n = len(val_df)
    market_tickers = val_df["market_ticker"].to_numpy()
    signal_ts_ns = to_ns(val_df["signal_ts"])
    entry_yes = val_df["entry_yes"].to_numpy(dtype=float)
    market_close_ns = to_ns(val_df["market_close_ts"])
    yes_won = val_df["yes_won"].to_numpy()

    # Pre-extract per-market trade data into numpy arrays for fast access
    market_arrays = {}
    for ticker, df in market_trades.items():
        if df is None or df.empty:
            continue
        ts_ns = to_ns(df["ts"])
        yp = df["yes_price"].to_numpy(dtype=float)
        market_arrays[ticker] = (ts_ns, yp)

    NS_PER_MIN = 60_000_000_000
    out = {}

    for tb_idx, (cfg_name, cfg) in enumerate(tb_configs):
        time_cap_ns = int(cfg.time_cap_min * NS_PER_MIN)
        for side in ["no", "yes"]:
            pnl_arr = np.full(n, np.nan)         # GROSS pnl in cents (v12)
            reason_arr = np.full(n, "", dtype=object)
            hold_arr = np.full(n, np.nan)
            entry_yp_arr = np.full(n, np.nan)    # YES price at entry (cents)
            exit_yp_arr = np.full(n, np.nan)     # YES price at exit (cents); for settle = settle yp

            for i in range(n):
                ticker = market_tickers[i]
                arrs = market_arrays.get(ticker)
                if arrs is None:
                    continue
                ts_ns, yp = arrs

                entry_ns = signal_ts_ns[i]
                close_ns = market_close_ns[i]
                cap_ns = entry_ns + time_cap_ns
                cutoff_ns = min(cap_ns, close_ns)

                ey = entry_yes[i]
                entry_value = (100.0 - ey) if side == "no" else ey

                # Subsequent trades within cutoff: ts > entry_ns and ts <= cutoff_ns
                start_idx = np.searchsorted(ts_ns, entry_ns, side="right")
                end_idx = np.searchsorted(ts_ns, cutoff_ns, side="right")

                exit_reason = None
                exit_pnl = 0.0       # GROSS pnl now (v12) - fees applied later
                exit_holding_ns = 0
                exit_yp_value = np.nan

                # v11: compute sigma_local from trailing yes_price changes
                # on this market, then scale TP/SL by k_sigma multipliers.
                sigma_lb = cfg.sigma_lookback
                sigma_start = max(0, start_idx - sigma_lb)
                if start_idx - sigma_start >= 5:
                    recent_yp = yp[sigma_start:start_idx]
                    if len(recent_yp) >= 2:
                        recent_changes = np.diff(recent_yp)
                        sigma_local = float(np.std(recent_changes, ddof=1)) if len(recent_changes) >= 2 else cfg.sigma_min_floor
                    else:
                        sigma_local = cfg.sigma_min_floor
                else:
                    sigma_local = cfg.sigma_min_floor
                sigma_local = max(sigma_local, cfg.sigma_min_floor)
                tp_threshold = cfg.tp_k_sigma * sigma_local
                sl_threshold = cfg.sl_k_sigma * sigma_local

                if end_idx > start_idx:
                    sub_ts = ts_ns[start_idx:end_idx]
                    sub_yp = yp[start_idx:end_idx]
                    if side == "no":
                        cur_value = 100.0 - sub_yp
                    else:
                        cur_value = sub_yp
                    cur_pnl = cur_value - entry_value

                    tp_hits = np.where(cur_pnl >= tp_threshold)[0]
                    sl_hits = np.where(cur_pnl <= -sl_threshold)[0]
                    first_tp = tp_hits[0] if tp_hits.size else len(cur_pnl)
                    first_sl = sl_hits[0] if sl_hits.size else len(cur_pnl)
                    first_hit = min(first_tp, first_sl)
                    if first_hit < len(cur_pnl):
                        if first_tp <= first_sl:
                            exit_reason = "tp"
                        else:
                            exit_reason = "sl"
                        exit_pnl = cur_pnl[first_hit]   # GROSS pnl (v12)
                        exit_holding_ns = int(sub_ts[first_hit] - entry_ns)
                        exit_yp_value = float(sub_yp[first_hit])

                if exit_reason is None:
                    # Reached cutoff without TP/SL
                    if cap_ns < close_ns:
                        # Time barrier - exit at last seen mark (or entry if no trades happened)
                        if end_idx > start_idx:
                            last_yp = yp[end_idx - 1]
                            last_value = (100.0 - last_yp) if side == "no" else last_yp
                            exit_pnl = (last_value - entry_value)   # GROSS (v12)
                            exit_yp_value = float(last_yp)
                        else:
                            exit_pnl = 0.0   # GROSS - no movement (v12; fees applied later)
                            exit_yp_value = float(ey)
                        exit_reason = "time"
                        exit_holding_ns = int(cutoff_ns - entry_ns)
                    else:
                        # Settlement
                        if side == "no":
                            settle_value = 0.0 if yes_won[i] else 100.0
                        else:
                            settle_value = 100.0 if yes_won[i] else 0.0
                        exit_pnl = (settle_value - entry_value)   # GROSS (v12)
                        exit_reason = "settle"
                        exit_holding_ns = int(close_ns - entry_ns)
                        # settle yp for consistency (no exit fee at settlement anyway)
                        exit_yp_value = 100.0 if (settle_value == 100.0 and side == "yes") or (settle_value == 0.0 and side == "no") else 0.0

                pnl_arr[i] = exit_pnl
                reason_arr[i] = exit_reason
                hold_arr[i] = exit_holding_ns / NS_PER_MIN
                entry_yp_arr[i] = float(ey)
                exit_yp_arr[i] = exit_yp_value

            out[(side, tb_idx)] = (pnl_arr, reason_arr, hold_arr, entry_yp_arr, exit_yp_arr)
    return out


def evaluate_strategy_fast(
    val_df: pd.DataFrame,
    precomputed: dict,
    signal_dates: np.ndarray,
    buffer: float,
    tb_idx: int,
    fee_mode: str = "taker",
    conf_thresh: float = 0.0,
) -> dict:
    """Cheap filter over precomputed TB outcomes for one (buffer, tb_idx) cell.

    v12 changes:
      - precomputed[(side, tb_idx)] now returns 5-tuple (gross_pnl, reason, hold,
        entry_yp, exit_yp). Fees applied here per fee_mode.
      - conf_thresh: extra filter - only trade when |predicted_P_no - 0.5| > conf_thresh
        (model confidence floor; AFML Ch10 bet sizing implicit-form)
    """
    pred_p_no = val_df["predicted_P_no"].to_numpy()
    gap = (pred_p_no - val_df["market_implied_P_no"].to_numpy())
    no_pnl_gross, no_reason, no_hold, no_entry_yp, no_exit_yp = precomputed[("no", tb_idx)]
    yes_pnl_gross, yes_reason, yes_hold, yes_entry_yp, yes_exit_yp = precomputed[("yes", tb_idx)]

    # Apply fees per fee_mode to convert gross -> net PnL
    no_pnl = vectorized_apply_fees(no_pnl_gross, no_entry_yp, no_exit_yp, no_reason, fee_mode)
    yes_pnl = vectorized_apply_fees(yes_pnl_gross, yes_entry_yp, yes_exit_yp, yes_reason, fee_mode)

    # Confidence filter: only trade where model conviction |p - 0.5| > conf_thresh
    conf_ok = np.abs(pred_p_no - 0.5) > conf_thresh

    no_mask = (gap > buffer) & ~np.isnan(no_pnl) & conf_ok
    yes_mask = (gap < -buffer) & ~np.isnan(yes_pnl) & conf_ok

    all_pnl = np.concatenate([no_pnl[no_mask], yes_pnl[yes_mask]])
    all_reason = np.concatenate([no_reason[no_mask], yes_reason[yes_mask]])
    all_hold = np.concatenate([no_hold[no_mask], yes_hold[yes_mask]])
    all_dates = np.concatenate([signal_dates[no_mask], signal_dates[yes_mask]])

    n = len(all_pnl)
    n_no = int(no_mask.sum())
    n_yes = int(yes_mask.sum())

    if n == 0:
        return {
            "buffer": buffer, "n_trades": 0, "n_no": 0, "n_yes": 0,
            "avg_pnl": float("nan"), "total_pnl": 0.0,
            "pct_pos_days": 0.0, "n_days": 0, "std_daily": 0.0,
            "mean_holding_min": float("nan"),
            "tp_pct": 0, "sl_pct": 0, "time_pct": 0, "settle_pct": 0,
        }

    daily = pd.Series(all_pnl).groupby(all_dates).sum()
    n_days = len(daily)
    pct_pos_days = float((daily > 0).mean()) if n_days else 0.0
    std_daily = float(daily.std()) if n_days > 1 else 0.0

    er = pd.Series(all_reason).value_counts(normalize=True)
    return {
        "buffer": buffer, "n_trades": n, "n_no": n_no, "n_yes": n_yes,
        "avg_pnl": float(np.mean(all_pnl)),
        "total_pnl": float(np.sum(all_pnl)),
        "pct_pos_days": pct_pos_days,
        "n_days": n_days,
        "std_daily": std_daily,
        "mean_holding_min": float(np.mean(all_hold)),
        "tp_pct": float(er.get("tp", 0.0) * 100),
        "sl_pct": float(er.get("sl", 0.0) * 100),
        "time_pct": float(er.get("time", 0.0) * 100),
        "settle_pct": float(er.get("settle", 0.0) * 100),
    }


def main(
    hours: int,
    max_trades_per_contract: int,
    n_folds: int = 5,
    fee_modes: list[str] | None = None,
    conf_threshes: list[float] | None = None,
    cache_dir: str | None = None,
) -> None:
    """v12: real Kalshi p-dependent fee model + confidence-filter sweep
    dimension + per-fold prediction caching. Same dataset + features + 5-fold
    purged CV as v11.

    fee_modes: list of fee assumptions to evaluate. Each gets its own verdict
        block in the output. Examples: ["flat", "taker", "maker", "mix"].
    conf_threshes: list of |predicted_P_no - 0.5| thresholds. 0.0 = no filter.
        AFML Ch10-style bet-size gating: only trade when model has conviction.
    cache_dir: if set, per-fold (test_df, precomputed) is pickled here so
        post-training sweeps with different fee/conf assumptions take seconds.
    """
    if fee_modes is None:
        fee_modes = ["flat", "taker", "maker"]
    if conf_threshes is None:
        conf_threshes = [0.0, 0.05, 0.10, 0.15]

    from src.validation import (
        purged_kfold_indices,
        deflated_sharpe_from_pnl,
        probability_of_backtest_overfitting,
        clustered_mda,
    )

    df, market_trades = build_dataset(hours, max_trades_per_contract)
    if len(df) < 500:
        console.print(f"[red]Only {len(df)} rows assembled - not enough for training.[/]")
        return

    df = df.sort_values("signal_ts").reset_index(drop=True)
    n = len(df)
    console.print(f"\n[bold]Total dataset: {n:,} rows[/]")

    # Configure strategy sweep cells. v11: VOL-SCALED BARRIERS (AFML Ch3).
    # Barriers = k_sigma x sigma_local where sigma_local is realized vol of yes_price
    # changes in the trailing 30 trades on each market. Auto-adapts to regime.
    buffers = [0.02, 0.05, 0.10]
    tb_configs = [
        ("k1.5,2min",     TBConfig(tp_k_sigma=1.5, sl_k_sigma=1.5, time_cap_min=2.0)),
        ("k1.5,5min",     TBConfig(tp_k_sigma=1.5, sl_k_sigma=1.5, time_cap_min=5.0)),
        ("k2.0,5min",     TBConfig(tp_k_sigma=2.0, sl_k_sigma=2.0, time_cap_min=5.0)),
        ("k2.0,10min",    TBConfig(tp_k_sigma=2.0, sl_k_sigma=2.0, time_cap_min=10.0)),
        ("k3.0,10min",    TBConfig(tp_k_sigma=3.0, sl_k_sigma=3.0, time_cap_min=10.0)),
        ("HTS-ish",       TBConfig(tp_k_sigma=99.0, sl_k_sigma=99.0, time_cap_min=15.0)),
    ]
    cell_keys = [(buf, idx, cfg_name) for buf in buffers for idx, (cfg_name, _) in enumerate(tb_configs)]
    n_cells = len(cell_keys)

    # Generate purged k-fold splits
    console.print(f"\n[bold]Generating {n_folds}-fold purged CV with 60-min embargo...[/]")
    fold_pairs = purged_kfold_indices(
        df["signal_ts"], df["market_close_ts"],
        n_splits=n_folds, embargo_minutes=60.0,
    )
    for k, (train_idx, test_idx) in enumerate(fold_pairs):
        console.print(
            f"  Fold {k+1}: train={len(train_idx):,}  test={len(test_idx):,}  "
            f"purged={n - len(train_idx) - len(test_idx):,}"
        )

    # Per-fold strategy results
    # Shape: fold_results[fold_idx][cell_idx] = dict with avg_pnl, etc.
    fold_results: list[list[dict]] = []
    fold_pnl_arrays: list[list[np.ndarray]] = []  # daily PnLs per cell per fold

    for fold_idx, (train_idx, test_idx) in enumerate(fold_pairs):
        console.print(f"\n[bold cyan]==== Fold {fold_idx + 1} of {n_folds} ====[/]")
        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)

        train_no_rate = train_df["label_no_wins"].mean()
        test_no_rate = test_df["label_no_wins"].mean()
        console.print(f"  Train NO-wins rate: {train_no_rate:.3f}  Test NO-wins rate: {test_no_rate:.3f}")

        X_train = train_df[FEATURE_COLS].to_numpy(dtype=float)
        y_train = train_df["label_no_wins"].to_numpy()
        X_test = test_df[FEATURE_COLS].to_numpy(dtype=float)
        y_test = test_df["label_no_wins"].to_numpy()

        train_weights = compute_sample_weights(train_df)

        console.print(f"  Training LightGBM (n_train={len(train_df):,})...")
        model = lgb.LGBMClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            num_leaves=15, min_child_samples=30, verbose=-1,
        )
        model.fit(X_train, y_train, sample_weight=train_weights)

        raw_p = model.predict_proba(X_test)[:, 1]
        test_df["predicted_P_no"] = raw_p
        ece = expected_calibration_error(raw_p, y_test)
        gap = test_df["predicted_P_no"] - test_df["market_implied_P_no"]
        console.print(
            f"  ECE={ece:.4f}  gap_mean={gap.mean():+.4f}  gap_std={gap.std():.4f}"
        )

        # Run strategy sweep on this fold's test set
        precomputed = precompute_tb_outcomes(test_df, market_trades, tb_configs)
        signal_dates = pd.to_datetime(test_df["signal_ts"], utc=True).dt.date.to_numpy()

        # v12: per-fold sweep is now (fee_mode x conf_thresh x buffer x tb_idx).
        # cell_results[fee_mode][conf_thresh] is a list aligned to cell_keys order.
        cell_results: dict = {}
        cell_daily_pnls: dict = {}
        pred_p_no_arr = test_df["predicted_P_no"].to_numpy()
        gap_arr_full = (test_df["predicted_P_no"] - test_df["market_implied_P_no"]).to_numpy()

        for fee_mode in fee_modes:
            cell_results[fee_mode] = {}
            cell_daily_pnls[fee_mode] = {}
            for conf_t in conf_threshes:
                fm_ct_cells = []
                fm_ct_daily = []
                for buf in buffers:
                    for tb_idx, (cfg_name, cfg) in enumerate(tb_configs):
                        r = evaluate_strategy_fast(
                            test_df, precomputed, signal_dates,
                            buf, tb_idx,
                            fee_mode=fee_mode, conf_thresh=conf_t,
                        )
                        fm_ct_cells.append(r)
                        # Per-day PnL series for deflated Sharpe + PBO
                        no_pg, no_reason, _, no_eyp, no_xyp = precomputed[("no", tb_idx)]
                        yes_pg, yes_reason, _, yes_eyp, yes_xyp = precomputed[("yes", tb_idx)]
                        no_pnl = vectorized_apply_fees(no_pg, no_eyp, no_xyp, no_reason, fee_mode)
                        yes_pnl = vectorized_apply_fees(yes_pg, yes_eyp, yes_xyp, yes_reason, fee_mode)
                        conf_ok = np.abs(pred_p_no_arr - 0.5) > conf_t
                        no_mask = (gap_arr_full > buf) & ~np.isnan(no_pnl) & conf_ok
                        yes_mask = (gap_arr_full < -buf) & ~np.isnan(yes_pnl) & conf_ok
                        all_pnl = np.concatenate([no_pnl[no_mask], yes_pnl[yes_mask]])
                        all_dates = np.concatenate([signal_dates[no_mask], signal_dates[yes_mask]])
                        if len(all_pnl) > 0:
                            daily = pd.Series(all_pnl).groupby(all_dates).sum().to_numpy()
                        else:
                            daily = np.array([0.0])
                        fm_ct_daily.append(daily)
                cell_results[fee_mode][conf_t] = fm_ct_cells
                cell_daily_pnls[fee_mode][conf_t] = fm_ct_daily

        fold_results.append(cell_results)
        fold_pnl_arrays.append(cell_daily_pnls)

        # v12: cache per-fold predictions + raw outcomes to disk so the sweep
        # can be re-run later (different fee_mode / conf_thresh) without
        # retraining. Cache size is small: ~50 MB per fold.
        if cache_dir is not None:
            os.makedirs(cache_dir, exist_ok=True)
            cache_data = {
                "test_df": test_df,
                "precomputed": precomputed,
                "signal_dates": signal_dates,
                "tb_configs_repr": [(name, cfg.tp_k_sigma, cfg.sl_k_sigma, cfg.time_cap_min) for name, cfg in tb_configs],
                "buffers": buffers,
                "fold_idx": fold_idx,
                "n_folds": n_folds,
            }
            cache_path = os.path.join(cache_dir, f"fold_{fold_idx + 1}.pkl")
            with open(cache_path, "wb") as f:
                pickle.dump(cache_data, f)
            console.print(f"  [dim]Cached fold {fold_idx + 1} to {cache_path}[/]")

        # Clustered MDA for this fold (AFML Ch8)
        # Only run on a subsample for speed - clustered MDA does n_clusters
        # x n_repeats predictions, can be slow on full test set
        mda_n_samples = min(50_000, len(test_df))
        sample_idx = np.random.default_rng(42 + fold_idx).choice(
            len(test_df), size=mda_n_samples, replace=False
        )
        try:
            mda_result = clustered_mda(
                model,
                X_test[sample_idx],
                y_test[sample_idx],
                feature_names=FEATURE_COLS,
                distance_threshold=0.5,
                n_repeats=3,
            )
            console.print(f"  Clustered MDA top 5 clusters:")
            for cid, fnames, imp in mda_result["clusters"][:5]:
                fname_str = ", ".join(fnames[:3]) + (
                    f" (+{len(fnames) - 3} more)" if len(fnames) > 3 else ""
                )
                console.print(f"    cluster {cid}: importance={imp:.3f} | {fname_str}")
            # Save for cross-fold aggregation
            if not hasattr(main, "_mda_per_fold"):
                main._mda_per_fold = []
            main._mda_per_fold.append(mda_result)
        except Exception as e:
            console.print(f"  [yellow]MDA failed this fold: {e}[/]")

    # ==== Aggregate per-cell across folds - for each (fee_mode, conf_thresh) ====
    n_trials_total = n_cells * n_folds * len(fee_modes) * len(conf_threshes)
    overall_best = None  # tuple: (overall_mean, fee_mode, conf_t, buf, cfg_name, fold_pnls, n_total_trades)

    for fee_mode in fee_modes:
        for conf_t in conf_threshes:
            console.print(
                f"\n[bold]==== AGGREGATED - fee_mode={fee_mode}  conf_thresh={conf_t:.2f} ====[/]\n"
            )
            summary_table = Table()
            for col in ["buffer", "TB cfg", "mean c", "std c",
                        "min c", "max c", "n_pos_folds", "DefSharpe", "n_total_trades"]:
                summary_table.add_column(col)

            cell_mean_pnls_matrix = []

            for cell_idx, (buf, tb_idx, cfg_name) in enumerate(cell_keys):
                avg_pnls_per_fold = [
                    fold_results[k][fee_mode][conf_t][cell_idx]["avg_pnl"]
                    for k in range(n_folds)
                ]
                n_trades_per_fold = [
                    fold_results[k][fee_mode][conf_t][cell_idx]["n_trades"]
                    for k in range(n_folds)
                ]
                avg_pnls_arr = np.array(avg_pnls_per_fold, dtype=float)
                finite = avg_pnls_arr[np.isfinite(avg_pnls_arr)]
                if finite.size == 0:
                    continue

                all_daily_pnls = np.concatenate([
                    fold_pnl_arrays[k][fee_mode][conf_t][cell_idx] for k in range(n_folds)
                ])
                ds = deflated_sharpe_from_pnl(all_daily_pnls, n_trials=n_trials_total)
                cell_mean_pnls_matrix.append(avg_pnls_arr)

                summary_table.add_row(
                    f"{buf:.2f}",
                    cfg_name,
                    f"{finite.mean():+.2f}",
                    f"{finite.std(ddof=1):.2f}" if finite.size > 1 else "-",
                    f"{finite.min():+.2f}",
                    f"{finite.max():+.2f}",
                    f"{int((finite > 0).sum())}/{finite.size}",
                    f"{ds['sharpe']:+.2f}/{ds['deflated_prob']:.2f}",
                    f"{sum(n_trades_per_fold):,}",
                )
            console.print(summary_table)

            # PBO for this (fee_mode, conf_t)
            if cell_mean_pnls_matrix:
                mat = np.array(cell_mean_pnls_matrix, dtype=float).T
                mat = np.nan_to_num(mat, nan=0.0)
                n_part = 4 if n_folds >= 4 else 2
                pbo_result = probability_of_backtest_overfitting(mat, n_partitions=n_part)
                console.print(
                    f"  PBO score: {pbo_result['pbo']:.3f}  "
                    f"stoch.dom.: {pbo_result['stochastic_dominance']:.3f}  "
                    f"(n_part={n_part}/{n_folds})"
                )

            # Best cell + verdict for this (fee_mode, conf_t)
            best_cell = None
            best_mean = -np.inf
            best_fold_pnls = None
            best_n_trades = 0
            for cell_idx, (buf, tb_idx, cfg_name) in enumerate(cell_keys):
                avg_pnls_per_fold = [
                    fold_results[k][fee_mode][conf_t][cell_idx]["avg_pnl"]
                    for k in range(n_folds)
                ]
                finite = np.array([p for p in avg_pnls_per_fold if np.isfinite(p)])
                if finite.size > 0:
                    m = float(finite.mean())
                    if m > best_mean:
                        best_mean = m
                        best_fold_pnls = finite
                        best_cell = (buf, cfg_name)
                        best_n_trades = sum(
                            fold_results[k][fee_mode][conf_t][cell_idx]["n_trades"]
                            for k in range(n_folds)
                        )

            if best_cell:
                buf, cfg_name = best_cell
                n_pos = int((best_fold_pnls > 0).sum())
                n_total = best_fold_pnls.size
                n_pos_threshold = (n_total // 2) + 1
                verdict_pass = best_mean > 0 and n_pos >= n_pos_threshold
                verdict_str = "[green]CANDIDATE[/]" if verdict_pass else "[red]NULL[/]"
                console.print(
                    f"  Best: buffer={buf:.2f} TB={cfg_name}  "
                    f"mean={best_mean:+.3f}c  pos={n_pos}/{n_total}  "
                    f"n_trades={best_n_trades:,}  VERDICT: {verdict_str}\n"
                    f"  Fold PnLs: [{', '.join(f'{p:+.2f}' for p in best_fold_pnls)}]"
                )
                # Track overall best across all fee_modes x conf_threshes
                if overall_best is None or best_mean > overall_best[0]:
                    overall_best = (best_mean, fee_mode, conf_t, buf, cfg_name, best_fold_pnls, best_n_trades)

    # ==== Overall summary ====
    if overall_best is not None:
        m, fee_mode, conf_t, buf, cfg_name, fold_pnls, ntr = overall_best
        n_pos = int((fold_pnls > 0).sum())
        n_total = fold_pnls.size
        n_pos_threshold = (n_total // 2) + 1
        verdict_pass = m > 0 and n_pos >= n_pos_threshold
        console.print(
            f"\n[bold]======== OVERALL BEST CELL ========[/]\n"
            f"  fee_mode={fee_mode}  conf_thresh={conf_t:.2f}  "
            f"buffer={buf:.2f}  TB={cfg_name}\n"
            f"  Mean PnL: {m:+.3f}c   Positive folds: {n_pos}/{n_total}   "
            f"n_trades: {ntr:,}\n"
            f"  Fold PnLs: [{', '.join(f'{p:+.2f}' for p in fold_pnls)}]\n"
            f"\n[bold]OVERALL VERDICT:[/]  "
            f"{'[green]CANDIDATE STRATEGY[/]  - worth paper trading' if verdict_pass else '[red]NULL[/]  - no cell meets criteria'}"
        )

    # ==== Aggregated clustered MDA across folds ====
    if hasattr(main, "_mda_per_fold") and main._mda_per_fold:
        console.print(f"\n[bold]==== Clustered MDA across {len(main._mda_per_fold)} folds ====[/]")
        # Aggregate per-cluster importance by feature membership
        # Each fold may produce different cluster assignments; aggregate by
        # frequency that each feature appears in a top-importance cluster
        feature_avg_importance: dict[str, list[float]] = {}
        for mda in main._mda_per_fold:
            for cid, fnames, imp in mda["clusters"]:
                for fn in fnames:
                    feature_avg_importance.setdefault(fn, []).append(imp)
        feature_summary = [
            (fn, float(np.mean(imps)), len(imps))
            for fn, imps in feature_avg_importance.items()
        ]
        feature_summary.sort(key=lambda x: -x[1])
        mda_table = Table()
        for col in ["feature", "mean_cluster_importance", "n_folds_present"]:
            mda_table.add_column(col)
        for fn, imp, n in feature_summary[:20]:
            tag = ""
            if fn in STRUCTURAL_FEATURE_COLS: tag = "[S] "
            elif fn in WHALE_FEATURE_COLS: tag = "[W] "
            elif fn in CROSS_VENUE_FEATURE_COLS: tag = "[CV]"
            elif fn in ORDERBOOK_FEATURE_COLS: tag = "[OB]"
            elif fn in CROSS_ASSET_FEATURE_COLS: tag = "[X] "
            elif fn in REGIME_FEATURE_COLS: tag = "(R) "
            elif fn == "minutes_to_settlement": tag = "(*) "
            else: tag = "    "
            mda_table.add_row(f"{tag} {fn}", f"{imp:.4f}", f"{n}/{len(main._mda_per_fold)}")
        console.print(mda_table)

    # Feature importance
    console.print(f"\n[bold]Feature importance (top 12):[/]")
    fi = model.feature_importances_
    fi_norm = fi / fi.sum() if fi.sum() > 0 else fi
    fi_t = Table()
    fi_t.add_column("feature")
    fi_t.add_column("importance")
    items = sorted(zip(FEATURE_COLS, fi_norm), key=lambda x: -x[1])[:22]
    for f, v in items:
        if f in STRUCTURAL_FEATURE_COLS:
            tag = "[S] "
        elif f in WHALE_FEATURE_COLS:
            tag = "[W] "
        elif f in CROSS_VENUE_FEATURE_COLS:
            tag = "[CV]"
        elif f in ORDERBOOK_FEATURE_COLS:
            tag = "[OB]"
        elif f in CROSS_ASSET_FEATURE_COLS:
            tag = "[X] "
        elif f == "minutes_to_settlement":
            tag = "(*) "
        elif f in REGIME_FEATURE_COLS:
            tag = "(R) "
        else:
            tag = "    "
        fi_t.add_row(f"{tag} {f}", f"{v:.3f}")
    console.print(fi_t)

    console.print(
        f"\n[dim]Any (buffer, TB-cfg) cell with avg PnL > 0c AND >50% positive days "
        f"AND >100 trades is real edge. Watch the (*) marker - if minutes_to_settlement "
        f"shows up in top features, the v1 design flaw was real and the model now uses "
        f"time-conditional probabilities.[/]"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=720)
    ap.add_argument(
        "--max-trades-per-contract", type=int, default=10000,
        help="Cap monitoring rows per contract (10000+ = use every trade; "
             "lower values uniformly subsample). Memory/speed control.",
    )
    ap.add_argument("--n-folds", type=int, default=5,
                    help="Number of purged k-fold CV folds (default 5).")
    ap.add_argument(
        "--fee-modes", type=str, default="flat,taker,maker",
        help="Comma-separated fee assumptions. Each gets its own verdict "
             "block. Options: flat (legacy 3c flat), taker (Kalshi 7%% * p(1-p)), "
             "maker (Kalshi 1.75%% * p(1-p)), mix (taker entry + maker exit).",
    )
    ap.add_argument(
        "--conf-threshes", type=str, default="0.0,0.05,0.10,0.15",
        help="Comma-separated |predicted_P_no - 0.5| thresholds. 0.0 = no "
             "filter. AFML Ch10-style bet-size gating.",
    )
    ap.add_argument(
        "--cache-dir", type=str, default="data/v12_cache",
        help="Directory to pickle per-fold (test_df + precomputed) data so "
             "future sweeps with different fee/conf assumptions skip retraining. "
             "Pass empty string to disable caching.",
    )
    args = ap.parse_args()
    fee_modes = [s.strip() for s in args.fee_modes.split(",") if s.strip()]
    conf_threshes = [float(s.strip()) for s in args.conf_threshes.split(",") if s.strip()]
    cache_dir = args.cache_dir if args.cache_dir else None
    main(
        hours=args.hours,
        max_trades_per_contract=args.max_trades_per_contract,
        n_folds=args.n_folds,
        fee_modes=fee_modes,
        conf_threshes=conf_threshes,
        cache_dir=cache_dir,
    )
