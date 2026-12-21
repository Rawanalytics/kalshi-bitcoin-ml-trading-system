"""Regime features for v2 meta-classifier.

The v1 meta-classifier showed time-of-day features (hour_sin/cos) dominating
feature importance at 52%. That suggests there's strong regime structure
the basic price/vol features don't capture. This module makes regime
indicators explicit:

    btc_drift_1h, btc_drift_4h:
        Short/medium-term BTC trend. Lets the model learn "in trending markets
        the bear-flow signal works differently than in mean-reverting markets."

    is_us_session, is_asia_session, is_eu_session:
        Binary indicators of current trading session. Already encoded weakly
        in hour_sin/cos but explicit binaries give the tree model cleaner splits.

    range_pct_24h:
        Where in the last 24h's [low, high] range is current price? 0=at low,
        1=at high. Captures "are we near a recent extreme?"

    dist_from_24h_high, dist_from_24h_low (log returns):
        Negative number indicating distance below 24h high / above 24h low.
        Different signal than range_pct because it scales by absolute price move.

    vol_regime:
        Current 30-bar realized vol divided by trailing 24h average vol.
        Captures "are we currently in a high-vol or low-vol regime?"

All features are computed VECTORIZED across all bars at once for speed,
then looked up at signal indices in the training pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_regime_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Compute regime features for every bar. Returns DataFrame with one row
    per bar in `bars` (preserving bars' RangeIndex order). Columns:

        btc_drift_1h, btc_drift_4h: log returns
        is_us_session, is_asia_session, is_eu_session: 0/1 binaries (UTC hour-based)
        range_pct_24h: float in [0, 1]
        dist_from_24h_high: log(current / 24h_high), <= 0
        dist_from_24h_low:  log(current / 24h_low),  >= 0
        vol_regime: current 30-bar vol / 24h-avg 30-bar vol
    """
    if "close_ts" not in bars.columns or "close" not in bars.columns:
        raise ValueError("bars must have close_ts and close columns")

    df = bars.sort_values("close_ts").reset_index(drop=True).copy()
    # Ensure proper datetime64 dtype regardless of how close_ts was loaded
    bar_ts_index = pd.DatetimeIndex(pd.to_datetime(df["close_ts"], utc=True))
    bar_ts = bar_ts_index.to_numpy().astype("datetime64[ns]")
    closes = df["close"].to_numpy(dtype=float)
    n = len(df)

    # --- Time-shifted lookups via searchsorted --------------------------------
    def lookup_close_at_offset(hours_back: float) -> np.ndarray:
        """For each bar at time T, return close at the most recent bar at or before T - hours_back.
        Returns close at bar 0 for early bars where no such history exists."""
        ts_offset = bar_ts - np.timedelta64(int(hours_back * 3600 * 1_000_000_000), "ns")
        idx = np.searchsorted(bar_ts, ts_offset, side="right") - 1
        idx = np.clip(idx, 0, n - 1)
        return closes[idx], idx

    close_1h_ago, idx_1h = lookup_close_at_offset(1.0)
    close_4h_ago, idx_4h = lookup_close_at_offset(4.0)

    # log returns; zero out where insufficient history
    btc_drift_1h = np.log(np.maximum(closes, 1e-12) / np.maximum(close_1h_ago, 1e-12))
    btc_drift_4h = np.log(np.maximum(closes, 1e-12) / np.maximum(close_4h_ago, 1e-12))
    # When idx_1h_ago == 0 AND we're in early bars, the calculation is meaningless
    early = bar_ts < (bar_ts[0] + np.timedelta64(int(3600 * 1_000_000_000), "ns"))
    btc_drift_1h[early] = 0.0
    early4 = bar_ts < (bar_ts[0] + np.timedelta64(int(4 * 3600 * 1_000_000_000), "ns"))
    btc_drift_4h[early4] = 0.0

    # --- 24h range features ---------------------------------------------------
    # For each bar, find max and min close over trailing 24h
    # Approach: use pandas rolling on a time-indexed series for clarity (slower
    # but correct and robust to gaps in trading)
    s_close = pd.Series(closes, index=pd.DatetimeIndex(bar_ts, name="ts"))
    high_24h = s_close.rolling("24h").max().to_numpy()
    low_24h = s_close.rolling("24h").min().to_numpy()
    rng = np.where(high_24h > low_24h, high_24h - low_24h, 1.0)
    range_pct_24h = (closes - low_24h) / rng
    range_pct_24h = np.clip(range_pct_24h, 0.0, 1.0)
    dist_from_24h_high = np.log(np.maximum(closes, 1e-12) / np.maximum(high_24h, 1e-12))
    dist_from_24h_low = np.log(np.maximum(closes, 1e-12) / np.maximum(low_24h, 1e-12))

    # --- Vol regime -----------------------------------------------------------
    # Need 30-bar realized vol at each point, then 24h avg of that.
    # 30-bar log return std:
    log_closes = np.log(np.maximum(closes, 1e-12))
    bar_returns = np.diff(log_closes, prepend=log_closes[0])
    s_ret = pd.Series(bar_returns, index=pd.DatetimeIndex(bar_ts))
    vol_30bar = s_ret.rolling(30, min_periods=10).std().to_numpy()
    s_vol = pd.Series(vol_30bar, index=pd.DatetimeIndex(bar_ts))
    avg_vol_24h = s_vol.rolling("24h", min_periods=10).mean().to_numpy()
    # ratio; guard divide-by-zero
    vol_regime = np.where(avg_vol_24h > 0, vol_30bar / avg_vol_24h, 1.0)
    vol_regime = np.nan_to_num(vol_regime, nan=1.0, posinf=1.0, neginf=1.0)

    # --- Trading sessions (UTC) -----------------------------------------------
    # Asia session: ~ UTC 00:00-09:00 (Tokyo open ~00 UTC, HK open ~01 UTC)
    # EU session:   ~ UTC 07:00-16:00 (London open ~07 UTC)
    # US session:   ~ UTC 13:00-22:00 (NY open ~13:30 UTC)
    hours = pd.DatetimeIndex(bar_ts).hour
    is_asia_session = ((hours >= 0) & (hours < 9)).astype(int)
    is_eu_session = ((hours >= 7) & (hours < 16)).astype(int)
    is_us_session = ((hours >= 13) & (hours < 22)).astype(int)

    out = pd.DataFrame({
        "btc_drift_1h": btc_drift_1h,
        "btc_drift_4h": btc_drift_4h,
        "is_us_session": is_us_session,
        "is_asia_session": is_asia_session,
        "is_eu_session": is_eu_session,
        "range_pct_24h": range_pct_24h,
        "dist_from_24h_high": dist_from_24h_high,
        "dist_from_24h_low": dist_from_24h_low,
        "vol_regime": vol_regime,
    })
    out.index = df.index  # align with sorted bars index
    return out


REGIME_FEATURE_COLS = [
    "btc_drift_1h", "btc_drift_4h",
    "is_us_session", "is_asia_session", "is_eu_session",
    "range_pct_24h", "dist_from_24h_high", "dist_from_24h_low",
    "vol_regime",
]
