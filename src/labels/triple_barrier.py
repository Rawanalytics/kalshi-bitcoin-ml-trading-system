"""Triple-barrier method for labeling (AFML Ch. 3).

Given a set of EVENT timestamps (e.g. from a CUSUM filter) and a price series,
we label each event by which of three barriers is hit first within a horizon:

    +1  upper horizontal barrier hit first   (take-profit on a long)
    -1  lower horizontal barrier hit first   (stop-loss on a long)
     0  vertical barrier (timeout) hit first

For our 15-min Kalshi market, the natural setup is:
    - upper barrier = strike + small buffer (favorable case if YES)
    - lower barrier = strike - small buffer (unfavorable case if YES)
    - vertical barrier = market settlement time (T_close)

But the triple barrier is also useful BEFORE settlement to teach the bot to
take profit / cut losses early on a position it's already in. We compute the
horizontal barriers as +/- alpha * sigma * sqrt(time_remaining), where sigma
is a recent realized volatility estimate.

This module gives us labels for supervised training of the secondary
(meta-labeling) model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def get_daily_vol(close: pd.Series, span: int = 100) -> pd.Series:
    """EWMA realized volatility on daily returns (AFML Ch.3.3)."""
    ret = close.pct_change()
    return ret.ewm(span=span).std()


def get_vertical_barriers(
    events_index: pd.DatetimeIndex, close_index: pd.DatetimeIndex, num_minutes: int
) -> pd.Series:
    """For each event timestamp, return the close-bar timestamp `num_minutes` later
    (or NaT if it falls past the data)."""
    t1 = close_index.searchsorted(events_index + pd.Timedelta(minutes=num_minutes))
    t1 = t1[t1 < len(close_index)]
    out = pd.Series(close_index[t1], index=events_index[: len(t1)])
    return out


def apply_triple_barrier(
    close: pd.Series,
    events: pd.DataFrame,
    pt_sl: tuple[float, float] = (1.0, 1.0),
    min_ret: float = 0.0,
) -> pd.DataFrame:
    """Apply triple-barrier labeling.

    :param close: pd.Series of close prices, indexed by ts.
    :param events: DataFrame with columns:
        - 't1':    pd.Timestamp of vertical barrier (timeout). NaT for no timeout.
        - 'trgt':  per-event target return magnitude (e.g. realized vol at event).
        - 'side':  optional, +1 for long, -1 for short. If present, barriers are scaled
                   by side (so sl/pt swap correctly for shorts).
    :param pt_sl: (profit_take_multiplier, stop_loss_multiplier). Each barrier is at
                  pt_sl[i] * trgt return distance from entry. Pass 0 to disable that side.
    :param min_ret: skip events whose target is below this (filter low-vol events).
    :returns: DataFrame with columns:
        - 't1':   the time the FIRST barrier was hit (or t1 if vertical hit first).
        - 'sl':   timestamp where lower barrier was hit (NaT if not hit).
        - 'pt':   timestamp where upper barrier was hit (NaT if not hit).
    """
    events = events[events["trgt"] >= min_ret].copy()
    out = events[["t1"]].copy()
    out["sl"] = pd.NaT
    out["pt"] = pd.NaT

    side = events.get("side", pd.Series(1.0, index=events.index))

    for loc, t1 in events["t1"].items():
        # Slice the close series from event time to vertical barrier
        path = close.loc[loc:t1]
        if path.empty:
            continue
        ret_path = (path / close.loc[loc] - 1) * side.loc[loc]
        trgt = events.loc[loc, "trgt"]

        if pt_sl[0] > 0:
            pt_hits = ret_path[ret_path > pt_sl[0] * trgt]
            if not pt_hits.empty:
                out.at[loc, "pt"] = pt_hits.index[0]
        if pt_sl[1] > 0:
            sl_hits = ret_path[ret_path < -pt_sl[1] * trgt]
            if not sl_hits.empty:
                out.at[loc, "sl"] = sl_hits.index[0]

        # First barrier hit overall (min of pt, sl, t1)
        candidates = [out.at[loc, "pt"], out.at[loc, "sl"], t1]
        candidates = [c for c in candidates if pd.notna(c)]
        if candidates:
            out.at[loc, "t1"] = min(candidates)

    return out


def triple_barrier_label(
    close: pd.Series, events_with_t1: pd.DataFrame
) -> pd.DataFrame:
    """Convert barrier-hit timestamps into +1/-1/0 labels.

    :param events_with_t1: output of apply_triple_barrier.
    :returns: DataFrame with 'ret' (realized return to first barrier) and 'bin' (label).
    """
    out = events_with_t1[["t1"]].copy()
    out["ret"] = close.loc[out["t1"].values].values / close.loc[out.index].values - 1
    out["bin"] = np.sign(out["ret"]).astype(int)
    return out
