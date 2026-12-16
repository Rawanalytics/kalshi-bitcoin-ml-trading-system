"""Order-flow microstructure features for BTC ticks.

Three things this module computes from raw Coinbase trade data:

    signed_dollar_flow(ts, window_s):
        sum over trades in (ts-window_s, ts] of (price * size * side),
        where side = +1 if buyer-initiated, -1 if seller-initiated.
        Captures net aggressive flow: positive = buyers in control,
        negative = sellers.

    flow_zscore_at_bars(ticks, bars, window_s, lookback_window):
        rolling z-score of signed flow at each bar close, against a trailing
        distribution. So |z|>1.5 means "the last `window_s` seconds saw
        unusually one-sided flow vs typical periods."

    large_trade_imbalance(ts, window_s, threshold_usd):
        net dollar flow restricted to trades >= threshold_usd. Whales tend to
        leave footprints; their net direction is more informative than retail.

The signals these enable (built downstream):

    sig_flow_z = +1 if flow_zscore_5m > +1.5 (strong buying pressure -> bet YES)
    sig_flow_z = -1 if flow_zscore_5m < -1.5 (strong selling pressure -> bet NO)
    sig_flow_z =  0 otherwise

The thesis: aggressive flow at the dollar bar close translates to BTC price
pressure that mechanically affects the BRTI mean over the next minute, which
is what Kalshi settles against. If Kalshi's market quote updates more slowly
than aggregate flow propagates, there's edge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def signed_dollar_volume(ticks: pd.DataFrame) -> pd.Series:
    """Per-tick signed dollar volume: price x size x side.

    Returns a Series indexed by tick timestamp. Sums of this series over a
    window give net aggressive flow.
    """
    return pd.Series(
        ticks["price"].to_numpy(dtype=float)
        * ticks["size"].to_numpy(dtype=float)
        * ticks["side"].to_numpy(dtype=float),
        index=pd.to_datetime(ticks["ts"], utc=True),
        name="signed_dollar",
    )


def signed_flow_at_bars(
    ticks: pd.DataFrame,
    bars: pd.DataFrame,
    *,
    window_s: int = 60,
) -> pd.Series:
    """For each bar close timestamp, sum signed dollar flow in (close_ts - window_s, close_ts].

    Uses 1-second resampling + rolling sum + numpy searchsorted for O(N+M log N)
    speed instead of O(NxM). Returns a Series indexed like `bars`.
    """
    if len(ticks) == 0 or len(bars) == 0:
        return pd.Series([], index=bars.index, name=f"signed_flow_{window_s}s", dtype=float)

    sd = signed_dollar_volume(ticks).sort_index()
    sd = sd[~sd.index.duplicated(keep="last")]

    per_sec = sd.resample("1s").sum().fillna(0.0)
    rolling = per_sec.rolling(window=window_s, min_periods=1).sum()

    # numpy-based asof lookup (avoids tz-aware/naive dtype headaches)
    rolling_ts = rolling.index.to_numpy()      # datetime64[ns], UTC values
    rolling_vals = rolling.to_numpy(dtype=float)
    bar_ts = pd.to_datetime(bars["close_ts"], utc=True).to_numpy()

    pos = np.searchsorted(rolling_ts, bar_ts, side="right") - 1
    pos = np.clip(pos, 0, len(rolling_vals) - 1)
    flow = rolling_vals[pos]

    return pd.Series(flow, index=bars.index, name=f"signed_flow_{window_s}s")


def flow_zscore_at_bars(
    ticks: pd.DataFrame,
    bars: pd.DataFrame,
    *,
    window_s: int = 60,
    rolling_bars: int = 200,
) -> pd.Series:
    """Z-score of signed flow at each bar close vs trailing `rolling_bars` distribution."""
    flow = signed_flow_at_bars(ticks, bars, window_s=window_s)
    mu = flow.rolling(window=rolling_bars, min_periods=30).mean()
    sd = flow.rolling(window=rolling_bars, min_periods=30).std(ddof=1)
    z = (flow - mu) / sd.replace(0, np.nan)
    return z.rename(f"flow_z_{window_s}s")


def large_trade_imbalance_at_bars(
    ticks: pd.DataFrame,
    bars: pd.DataFrame,
    *,
    window_s: int = 300,
    threshold_usd: float = 10_000.0,
) -> pd.Series:
    """Net signed dollar flow restricted to trades >= threshold_usd, over (close_ts - window_s, close_ts]."""
    if len(ticks) == 0 or len(bars) == 0:
        return pd.Series([], index=bars.index, dtype=float)

    dollar_per_tick = ticks["price"].to_numpy(dtype=float) * ticks["size"].to_numpy(dtype=float)
    mask = dollar_per_tick >= threshold_usd
    if not mask.any():
        return pd.Series(np.zeros(len(bars)), index=bars.index, name="large_trade_flow")

    big = ticks.loc[mask].copy()
    big["signed"] = (
        big["price"].to_numpy(dtype=float)
        * big["size"].to_numpy(dtype=float)
        * big["side"].to_numpy(dtype=float)
    )
    s = pd.Series(
        big["signed"].to_numpy(),
        index=pd.to_datetime(big["ts"], utc=True),
    ).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    per_sec = s.resample("1s").sum().fillna(0.0)
    rolling = per_sec.rolling(window=window_s, min_periods=1).sum()

    rolling_ts = rolling.index.to_numpy()
    rolling_vals = rolling.to_numpy(dtype=float)
    bar_ts = pd.to_datetime(bars["close_ts"], utc=True).to_numpy()
    pos = np.searchsorted(rolling_ts, bar_ts, side="right") - 1
    pos = np.clip(pos, 0, len(rolling_vals) - 1)
    flow = rolling_vals[pos]
    return pd.Series(flow, index=bars.index, name="large_trade_flow")


def compute_flow_signals(
    flow_z: pd.Series, *, threshold: float = 1.5
) -> pd.Series:
    """Generate primary signals from a flow z-score series.

    Convention (MOMENTUM interpretation - bet WITH the flow):
        flow_z > +threshold -> +1 (strong buying -> bet YES, expect price up)
        flow_z < -threshold -> -1 (strong selling -> bet NO, expect price down)
        else                   -> 0
    """
    sigs = np.zeros(len(flow_z), dtype=int)
    arr = flow_z.fillna(0.0).to_numpy()
    sigs[arr > threshold] = 1
    sigs[arr < -threshold] = -1
    return pd.Series(sigs, index=flow_z.index)
