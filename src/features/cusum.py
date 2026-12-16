"""Symmetric CUSUM filter for event-based sampling (AFML Ch. 2.5.2.1).

The filter scans a price series and emits an "event" timestamp every time the
cumulative log-return since the last reset exceeds +/- threshold h.

Use cases:
    - Trigger model evaluation only on meaningful price moves (not on every tick).
    - Down-sample a noisy series to "interesting" moments.
    - Define the EVENT timestamps that triple-barrier labeling will operate on.

This is one of the most useful tools in AFML for our problem: instead of asking
the model "what should I do every second?", we ask "the price just moved h%, what
should I do?". That's a much sharper question and avoids feeding the model lots
of nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cusum_filter(prices: pd.Series, h: float) -> pd.DatetimeIndex:
    """Run a symmetric CUSUM filter on log-prices and return event timestamps.

    :param prices: pd.Series indexed by timestamp, values are prices (we log them).
    :param h: positive threshold in log-return units. e.g. h=0.001 ~= 10 bps move.
    :returns: DatetimeIndex of event timestamps where the filter fired.
    """
    if h <= 0:
        raise ValueError("h must be positive")

    log_returns = np.log(prices).diff().dropna()
    s_pos = 0.0
    s_neg = 0.0
    events: list[pd.Timestamp] = []

    for ts, r in log_returns.items():
        s_pos = max(0.0, s_pos + r)
        s_neg = min(0.0, s_neg + r)
        if s_neg < -h:
            events.append(ts)
            s_neg = 0.0
        elif s_pos > h:
            events.append(ts)
            s_pos = 0.0

    return pd.DatetimeIndex(events)
