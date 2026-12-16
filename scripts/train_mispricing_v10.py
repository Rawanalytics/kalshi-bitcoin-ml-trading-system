"""Mispricing framework v10 - v9 + Kalshi whale-detection features.

Result of v9: the cross-venue features ranked in the top 18 (binance_us_ret_300s
at #8, 6% importance), but the PnL stayed negative in every cell.

Idea for v10: large traders on Kalshi (whales) are usually better informed than
retail. The direction of the recent whale flow may show which way the market
leans, beyond what the displayed price shows.

Features (8, on top of the 32 of v9):
    whale_count_60s, whale_count_300s:
        number of trades above the whale threshold in the window
    whale_signed_flow_60s, whale_signed_flow_300s:
        signed dollar volume of the whale trades (positive = YES buying)
    whale_yes_minus_no_60s: whale-YES count minus whale-NO count, last 60s
    time_since_last_whale:  seconds since the most recent whale trade
    largest_recent_60s:     dollar value of the biggest single trade in the last 60s
    whale_intensity:        z-score of recent trade sizes against a trailing baseline

Whale threshold: the 95th percentile of the trade sizes in the trailing 1000
trades of the same market. Data: the Kalshi trade parquets, no new backfill.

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
"""

from __future__ import annotations

import argparse
import logging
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
    tp_cents: float          # exit when our position has gained this much (per contract)
    sl_cents: float          # exit when our position has lost this much
    time_cap_min: float      # exit at this many minutes after entry (regardless)
    fee_cents: float = 3.0   # per-trade fee in cents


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

    last_seen_yes = entry_yes_price
    last_seen_ts = entry_ts
    for ts, yes_price in zip(subsequent["ts"].to_numpy(), subsequent["yes_price"].to_numpy()):
        last_seen_yes = float(yes_price)
        last_seen_ts = pd.Timestamp(ts).tz_localize("UTC") if pd.Timestamp(ts).tzinfo is None else pd.Timestamp(ts)
        cur_value = _bet_value(side, last_seen_yes)
        pnl = cur_value - entry_value  # gross per contract, no fees
        if pnl >= config.tp_cents:
            holding = (last_seen_ts - entry_ts).total_seconds() / 60.0
            return TBOutcome(
                exit_reason="tp",
                pnl_net=pnl - 2 * config.fee_cents,  # entry + exit fee
                holding_min=holding,
            )
        if pnl <= -config.sl_cents:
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

            minutes_to_settlement = float(
                (contract_close_ts - trade_ts).total_seconds() / 60.0
            )

            rows.append({
                "ret_1": feat.ret_1, "ret_3": feat.ret_3, "ret_5": feat.ret_5, "ret_10": feat.ret_10,
                "vol_10": feat.vol_10, "vol_30": feat.vol_30,
                "z_10": feat.z_10, "z_30": feat.z_30, "z_60": feat.z_60,
                "volume_ratio_10": feat.volume_ratio_10,
                "hour_sin": feat.hour_sin, "hour_cos": feat.hour_cos,
                **{c: regime_feat[c] for c in REGIME_FEATURE_COLS},
                "minutes_to_settlement": minutes_to_settlement,
                **cross_feat,    # 8 cross-asset latency-arb features (v5)
                **ob_feat,       # 8 orderbook features (v7)
                **cv_feat,       # 8 cross-venue divergence features (v9)
                **whale_feat,    # 8 v10 whale-detection features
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

FEATURE_COLS = (
    [
        "ret_1", "ret_3", "ret_5", "ret_10",
        "vol_10", "vol_30",
        "z_10", "z_30", "z_60",
        "volume_ratio_10",
        "hour_sin", "hour_cos",
    ]
    + REGIME_FEATURE_COLS
    + ["minutes_to_settlement"]
    + CROSS_ASSET_FEATURE_COLS   # 8 cross-asset latency-arb features (v5)
    + ORDERBOOK_FEATURE_COLS     # 8 Kalshi orderbook microstructure features (v6/v7)
    + CROSS_VENUE_FEATURE_COLS   # 8 cross-venue divergence features (v9, Coinbase vs Binance.US)
    + WHALE_FEATURE_COLS         # 8 v10 whale-detection features on Kalshi trades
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


def precompute_tb_outcomes(
    val_df: pd.DataFrame,
    market_trades: dict,
    tb_configs: list,
) -> dict:
    """Pre-compute TB outcomes for every val row x every (side, tb_config).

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
            pnl_arr = np.full(n, np.nan)
            reason_arr = np.full(n, "", dtype=object)
            hold_arr = np.full(n, np.nan)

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
                exit_pnl = 0.0
                exit_holding_ns = 0

                if end_idx > start_idx:
                    sub_ts = ts_ns[start_idx:end_idx]
                    sub_yp = yp[start_idx:end_idx]
                    if side == "no":
                        cur_value = 100.0 - sub_yp
                    else:
                        cur_value = sub_yp
                    cur_pnl = cur_value - entry_value

                    tp_hits = np.where(cur_pnl >= cfg.tp_cents)[0]
                    sl_hits = np.where(cur_pnl <= -cfg.sl_cents)[0]
                    first_tp = tp_hits[0] if tp_hits.size else len(cur_pnl)
                    first_sl = sl_hits[0] if sl_hits.size else len(cur_pnl)
                    first_hit = min(first_tp, first_sl)
                    if first_hit < len(cur_pnl):
                        if first_tp <= first_sl:
                            exit_reason = "tp"
                        else:
                            exit_reason = "sl"
                        exit_pnl = cur_pnl[first_hit] - 2 * cfg.fee_cents
                        exit_holding_ns = int(sub_ts[first_hit] - entry_ns)

                if exit_reason is None:
                    # Reached cutoff without TP/SL
                    if cap_ns < close_ns:
                        # Time barrier - exit at last seen mark (or entry if no trades happened)
                        if end_idx > start_idx:
                            last_yp = yp[end_idx - 1]
                            last_value = (100.0 - last_yp) if side == "no" else last_yp
                            exit_pnl = (last_value - entry_value) - 2 * cfg.fee_cents
                        else:
                            exit_pnl = -2 * cfg.fee_cents  # no movement, just paid fees
                        exit_reason = "time"
                        exit_holding_ns = int(cutoff_ns - entry_ns)
                    else:
                        # Settlement
                        if side == "no":
                            settle_value = 0.0 if yes_won[i] else 100.0
                        else:
                            settle_value = 100.0 if yes_won[i] else 0.0
                        exit_pnl = (settle_value - entry_value) - cfg.fee_cents
                        exit_reason = "settle"
                        exit_holding_ns = int(close_ns - entry_ns)

                pnl_arr[i] = exit_pnl
                reason_arr[i] = exit_reason
                hold_arr[i] = exit_holding_ns / NS_PER_MIN

            out[(side, tb_idx)] = (pnl_arr, reason_arr, hold_arr)
    return out


def evaluate_strategy_fast(
    val_df: pd.DataFrame,
    precomputed: dict,
    signal_dates: np.ndarray,
    buffer: float,
    tb_idx: int,
) -> dict:
    """Cheap filter over precomputed TB outcomes for one (buffer, tb_idx) cell."""
    gap = (val_df["predicted_P_no"] - val_df["market_implied_P_no"]).to_numpy()
    no_pnl, no_reason, no_hold = precomputed[("no", tb_idx)]
    yes_pnl, yes_reason, yes_hold = precomputed[("yes", tb_idx)]

    no_mask = (gap > buffer) & ~np.isnan(no_pnl)
    yes_mask = (gap < -buffer) & ~np.isnan(yes_pnl)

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


def main(hours: int, max_trades_per_contract: int) -> None:
    df, market_trades = build_dataset(hours, max_trades_per_contract)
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

    # AFML Ch4 sample weights - make each contract contribute equal weight
    train_weights = compute_sample_weights(train_df)
    cal_weights = compute_sample_weights(cal_df)
    n_train_contracts = train_df["market_ticker"].nunique()
    n_cal_contracts = cal_df["market_ticker"].nunique()
    console.print(
        f"\n[bold]AFML Ch4 sample weights:[/]\n"
        f"  train: {len(train_weights):,} rows -> ~{n_train_contracts} effective contracts "
        f"(weight range {train_weights.min():.4f}..{train_weights.max():.4f})\n"
        f"  cal:   {len(cal_weights):,} rows -> ~{n_cal_contracts} effective contracts "
        f"(weight range {cal_weights.min():.4f}..{cal_weights.max():.4f})"
    )

    console.print(f"\n[bold]Training LightGBM (P(NO wins) | features + minutes_to_settlement)...[/]")
    model = lgb.LGBMClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        num_leaves=15, min_child_samples=30, verbose=-1,
    )
    model.fit(X_train, y_train, sample_weight=train_weights)

    # v8a: SKIP isotonic calibration. v7 showed raw ECE 0.052 (well-calibrated)
    # vs isotonic ECE 0.136 (worse - cal/val regime mismatch corrupted the
    # mapping). Use raw model probabilities directly.
    raw_p = model.predict_proba(X_val)[:, 1]
    val_df["predicted_P_no"] = raw_p
    ece_raw = expected_calibration_error(raw_p, y_val)
    console.print(f"\n[bold]Calibration ECE on val (raw, no isotonic):[/]")
    console.print(f"  raw: {ece_raw:.4f}")

    gap = val_df["predicted_P_no"] - val_df["market_implied_P_no"]
    console.print(f"\n[bold]Gap (model_P_no - market_implied_P_no) on val:[/]")
    console.print(
        f"  mean: {gap.mean():+.4f}, std: {gap.std():.4f}, "
        f"P5: {gap.quantile(0.05):+.4f}, P95: {gap.quantile(0.95):+.4f}"
    )

    # Strategy evaluation: sweep over buffer x TB config
    console.print(f"\n[bold]Strategy sweep (buffer x TB config):[/]")
    buffers = [0.02, 0.05, 0.10]
    tb_configs = [
        ("tight,2min",   TBConfig(tp_cents=2.0, sl_cents=2.0, time_cap_min=2.0)),
        ("tight,5min",   TBConfig(tp_cents=2.0, sl_cents=2.0, time_cap_min=5.0)),
        ("medium,5min",  TBConfig(tp_cents=4.0, sl_cents=4.0, time_cap_min=5.0)),
        ("medium,10min", TBConfig(tp_cents=4.0, sl_cents=4.0, time_cap_min=10.0)),
        ("wide,10min",   TBConfig(tp_cents=8.0, sl_cents=8.0, time_cap_min=10.0)),
        ("HTS-ish",      TBConfig(tp_cents=99.0, sl_cents=99.0, time_cap_min=15.0)),
    ]

    console.print(f"  pre-computing TB outcomes (one pass over all val rows x {len(tb_configs)} TB configs x 2 sides)...")
    precomputed = precompute_tb_outcomes(val_df, market_trades, tb_configs)
    console.print(f"  done")

    # Pre-extract date array once for daily groupby
    signal_dates = pd.to_datetime(val_df["signal_ts"], utc=True).dt.date.to_numpy()

    t = Table()
    for col in [
        "buffer", "TB cfg", "n", "NO/YES",
        "avg c", "tot c", "% pos days", "n days",
        "hold min", "tp%", "sl%", "time%", "settle%",
    ]:
        t.add_column(col)

    for buf in buffers:
        for tb_idx, (cfg_name, cfg) in enumerate(tb_configs):
            r = evaluate_strategy_fast(val_df, precomputed, signal_dates, buf, tb_idx)
            t.add_row(
                f"{buf:.2f}",
                cfg_name,
                f"{r['n_trades']}",
                f"{r['n_no']}/{r['n_yes']}",
                f"{r['avg_pnl']:+.2f}" if not np.isnan(r['avg_pnl']) else "-",
                f"{r['total_pnl']:+,.0f}",
                f"{100*r['pct_pos_days']:.0f}%",
                f"{r['n_days']}",
                f"{r['mean_holding_min']:.1f}" if not np.isnan(r['mean_holding_min']) else "-",
                f"{r['tp_pct']:.0f}",
                f"{r['sl_pct']:.0f}",
                f"{r['time_pct']:.0f}",
                f"{r['settle_pct']:.0f}",
            )
    console.print(t)

    # Feature importance
    console.print(f"\n[bold]Feature importance (top 12):[/]")
    fi = model.feature_importances_
    fi_norm = fi / fi.sum() if fi.sum() > 0 else fi
    fi_t = Table()
    fi_t.add_column("feature")
    fi_t.add_column("importance")
    items = sorted(zip(FEATURE_COLS, fi_norm), key=lambda x: -x[1])[:22]
    for f, v in items:
        if f in WHALE_FEATURE_COLS:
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
    args = ap.parse_args()
    main(hours=args.hours, max_trades_per_contract=args.max_trades_per_contract)
