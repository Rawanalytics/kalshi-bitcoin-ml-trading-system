"""AFML Chapter 2 bars: dollar bars and dollar imbalance bars.

Why not time bars?
    Time bars sample on a wall clock, not on information arrival. AFML shows
    they have undesirable statistical properties (serial correlation,
    heteroscedasticity, fat tails clustered in active periods).

Dollar bars:
    Sample one bar per fixed dollar volume traded. Naturally adapts to
    activity: more bars when the market is busy, fewer when it sleeps.
    Better statistical properties for downstream ML.

Dollar imbalance bars (DIBs):
    Sample one bar each time the running sum of *signed* dollar flow exceeds
    an EWMA-adapted threshold. Each bar represents an "informed flow event".
    Useful for predicting near-term direction.

Inputs are tick-level trades with: timestamp, price, size, side(+1 buy / -1 sell).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Bar:
    """A single OHLCV+ bar produced by one of the bar-builders."""

    open_ts: pd.Timestamp
    close_ts: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float           # base units (BTC)
    dollar_volume: float    # USD
    n_ticks: int
    signed_dollar_flow: float = 0.0  # sum of side * price * size, only filled by DIBs


def dollar_bars(ticks: pd.DataFrame, dollar_threshold: float) -> pd.DataFrame:
    """Build dollar bars from tick data.

    :param ticks: DataFrame with columns ['ts', 'price', 'size', 'side'] sorted by ts.
                  side is +1 for buyer-initiated, -1 for seller-initiated trades.
                  size is in BASE units (BTC).
    :param dollar_threshold: USD volume per bar. e.g. 50_000 means new bar every $50k traded.
    :returns: DataFrame of Bar fields.
    """
    _validate_ticks(ticks)
    bars: list[Bar] = []
    cur = _empty_accumulator()

    for ts, price, size, side in ticks[["ts", "price", "size", "side"]].itertuples(index=False):
        dollar = price * size
        if cur["n"] == 0:
            cur["open_ts"] = ts
            cur["open"] = price
            cur["high"] = price
            cur["low"] = price
        cur["close_ts"] = ts
        cur["high"] = max(cur["high"], price)
        cur["low"] = min(cur["low"], price)
        cur["close"] = price
        cur["volume"] += size
        cur["dollar"] += dollar
        cur["n"] += 1

        if cur["dollar"] >= dollar_threshold:
            bars.append(_emit_bar(cur))
            cur = _empty_accumulator()

    return pd.DataFrame([b.__dict__ for b in bars])


def dollar_imbalance_bars(
    ticks: pd.DataFrame,
    *,
    initial_T: int = 1000,           # initial expected bar size (in ticks) for warmup
    initial_b_prob: float = 0.5,     # initial P(buy) estimate
    ewma_alpha: float = 0.05,        # EWMA smoothing for both T and b_prob
) -> pd.DataFrame:
    """Build dollar imbalance bars (DIB) per AFML Ch.2.3.2.

    A DIB closes when the absolute cumulative signed dollar flow exceeds the
    EWMA-tracked expectation:
        |sum( side_i * price_i * size_i )|  >  E[T] * |2*P(buy) - 1| * E[dollar_per_tick]

    The expectations adapt as we observe bars, making the bars self-calibrating
    to changing market conditions. Each bar is "one expected unit of imbalance."

    Note: this is a simplified, robust implementation. AFML gives a fuller
    treatment with PIN models. We start simple.
    """
    _validate_ticks(ticks)
    bars: list[Bar] = []
    cur = _empty_accumulator()
    cur["signed_dollar"] = 0.0

    expected_T = float(initial_T)
    expected_b_prob = float(initial_b_prob)
    expected_dollar_per_tick = ticks["price"].iloc[0] * ticks["size"].iloc[0]

    for ts, price, size, side in ticks[["ts", "price", "size", "side"]].itertuples(index=False):
        dollar = price * size
        signed = side * dollar

        if cur["n"] == 0:
            cur["open_ts"] = ts
            cur["open"] = price
            cur["high"] = price
            cur["low"] = price
        cur["close_ts"] = ts
        cur["high"] = max(cur["high"], price)
        cur["low"] = min(cur["low"], price)
        cur["close"] = price
        cur["volume"] += size
        cur["dollar"] += dollar
        cur["signed_dollar"] += signed
        cur["n"] += 1

        # Threshold = expected ticks * expected per-tick imbalance
        # E[imbalance_per_tick] = (2*p - 1) * E[dollar_per_tick]
        per_tick_imbalance = abs(2 * expected_b_prob - 1) * expected_dollar_per_tick
        threshold = max(expected_T * per_tick_imbalance, expected_dollar_per_tick)

        if abs(cur["signed_dollar"]) >= threshold:
            bar = _emit_bar(cur, signed=cur["signed_dollar"])
            bars.append(bar)

            # Update expectations
            expected_T = (1 - ewma_alpha) * expected_T + ewma_alpha * cur["n"]
            buy_count = (
                (ticks["side"].iloc[len(ticks) - cur["n"] : len(ticks)] == 1).sum()
                if cur["n"] <= len(ticks)
                else 0
            )
            # Simpler online estimate: fraction of |signed| from buys
            new_b = (cur["signed_dollar"] / cur["dollar"] + 1) / 2 if cur["dollar"] > 0 else 0.5
            expected_b_prob = (1 - ewma_alpha) * expected_b_prob + ewma_alpha * new_b
            expected_dollar_per_tick = (
                (1 - ewma_alpha) * expected_dollar_per_tick
                + ewma_alpha * (cur["dollar"] / cur["n"])
            )

            cur = _empty_accumulator()
            cur["signed_dollar"] = 0.0

    return pd.DataFrame([b.__dict__ for b in bars])


# --- helpers -----------------------------------------------------------------


def _empty_accumulator() -> dict:
    return {
        "open_ts": None,
        "close_ts": None,
        "open": np.nan,
        "high": -np.inf,
        "low": np.inf,
        "close": np.nan,
        "volume": 0.0,
        "dollar": 0.0,
        "n": 0,
    }


def _emit_bar(cur: dict, *, signed: float = 0.0) -> Bar:
    return Bar(
        open_ts=cur["open_ts"],
        close_ts=cur["close_ts"],
        open=cur["open"],
        high=cur["high"],
        low=cur["low"],
        close=cur["close"],
        volume=cur["volume"],
        dollar_volume=cur["dollar"],
        n_ticks=cur["n"],
        signed_dollar_flow=signed,
    )


def _validate_ticks(ticks: pd.DataFrame) -> None:
    required = {"ts", "price", "size", "side"}
    missing = required - set(ticks.columns)
    if missing:
        raise ValueError(f"ticks DataFrame missing columns: {missing}")
    if not ticks["ts"].is_monotonic_increasing:
        raise ValueError("ticks must be sorted by ts ascending")
