"""Streaming versions of the AFML bars (Ch. 2).

The batch implementations in `src/data/bars.py` operate on a full DataFrame.
For live ingestion we need tick-by-tick aggregators that emit a Bar exactly
when one closes - same math, same outputs, just incremental.

Contract guarantee (enforced by `tests/test_bar_aggregator.py`):
  for any list of ticks T,
      sum(streaming_builder.on_tick(t) for t in T) == batch builder applied to T.

Two builders provided here:
  StreamingDollarBarBuilder         - one bar per fixed dollar volume.
  StreamingDollarImbalanceBarBuilder - one bar per E[T]*E[imbalance] worth of
                                       signed dollar flow (AFML 2.3.2).

Both are pure-function over their state: same inputs in, same outputs out.
No I/O. The ingestion script wires them up to the WebSocket.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.bars import Bar


# --- dollar bars ------------------------------------------------------------


class StreamingDollarBarBuilder:
    """Emits one Bar each time accumulated dollar volume crosses `threshold`."""

    def __init__(self, threshold: float):
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        self._threshold = threshold
        self._reset()

    def _reset(self) -> None:
        self._open_ts: pd.Timestamp | None = None
        self._close_ts: pd.Timestamp | None = None
        self._open: float = float("nan")
        self._high: float = float("-inf")
        self._low: float = float("inf")
        self._close: float = float("nan")
        self._volume: float = 0.0
        self._dollar: float = 0.0
        self._n: int = 0

    def on_tick(
        self,
        ts: pd.Timestamp,
        price: float,
        size: float,
        side: int,
    ) -> Bar | None:
        """Update the in-progress bar with one tick. Return Bar if it closed."""
        dollar = price * size
        if self._n == 0:
            self._open_ts = ts
            self._open = price
            self._high = price
            self._low = price
        self._close_ts = ts
        self._high = max(self._high, price)
        self._low = min(self._low, price)
        self._close = price
        self._volume += size
        self._dollar += dollar
        self._n += 1

        if self._dollar >= self._threshold:
            bar = self._emit()
            self._reset()
            return bar
        return None

    def _emit(self) -> Bar:
        return Bar(
            open_ts=self._open_ts,  # type: ignore[arg-type]
            close_ts=self._close_ts,  # type: ignore[arg-type]
            open=self._open,
            high=self._high,
            low=self._low,
            close=self._close,
            volume=self._volume,
            dollar_volume=self._dollar,
            n_ticks=self._n,
        )


# --- dollar imbalance bars --------------------------------------------------


@dataclass
class _DIBState:
    expected_T: float          # expected ticks per bar
    expected_b_prob: float     # expected P(buy aggressor)
    expected_dollar: float     # expected dollars per tick


class StreamingDollarImbalanceBarBuilder:
    """Emits a Bar when |sum side*price*size| exceeds an EWMA-tracked threshold.

    Mirrors `dollar_imbalance_bars` in src/data/bars.py. See that module's
    docstring for the methodology explanation.
    """

    def __init__(
        self,
        *,
        initial_T: int = 1000,
        initial_b_prob: float = 0.5,
        ewma_alpha: float = 0.05,
    ):
        """`expected_dollar_per_tick` is bootstrapped from the FIRST tick we see
        (matching the batch implementation). This avoids having to
        guess a per-instrument value."""
        self._alpha = ewma_alpha
        self._state = _DIBState(
            expected_T=float(initial_T),
            expected_b_prob=float(initial_b_prob),
            expected_dollar=float("nan"),  # bootstrapped on first tick
        )
        self._first_tick_seen = False
        self._reset()

    def _reset(self) -> None:
        self._open_ts: pd.Timestamp | None = None
        self._close_ts: pd.Timestamp | None = None
        self._open: float = float("nan")
        self._high: float = float("-inf")
        self._low: float = float("inf")
        self._close: float = float("nan")
        self._volume: float = 0.0
        self._dollar: float = 0.0
        self._signed_dollar: float = 0.0
        self._n: int = 0

    def on_tick(
        self,
        ts: pd.Timestamp,
        price: float,
        size: float,
        side: int,
    ) -> Bar | None:
        dollar = price * size
        signed = side * dollar

        # Bootstrap expected_dollar_per_tick from the very first tick.
        if not self._first_tick_seen:
            self._state.expected_dollar = dollar
            self._first_tick_seen = True

        if self._n == 0:
            self._open_ts = ts
            self._open = price
            self._high = price
            self._low = price
        self._close_ts = ts
        self._high = max(self._high, price)
        self._low = min(self._low, price)
        self._close = price
        self._volume += size
        self._dollar += dollar
        self._signed_dollar += signed
        self._n += 1

        per_tick_imb = abs(2 * self._state.expected_b_prob - 1) * self._state.expected_dollar
        threshold = max(self._state.expected_T * per_tick_imb, self._state.expected_dollar)

        if abs(self._signed_dollar) >= threshold:
            bar = Bar(
                open_ts=self._open_ts,  # type: ignore[arg-type]
                close_ts=self._close_ts,  # type: ignore[arg-type]
                open=self._open,
                high=self._high,
                low=self._low,
                close=self._close,
                volume=self._volume,
                dollar_volume=self._dollar,
                n_ticks=self._n,
                signed_dollar_flow=self._signed_dollar,
            )
            self._update_expectations()
            self._reset()
            return bar
        return None

    def _update_expectations(self) -> None:
        a = self._alpha
        self._state.expected_T = (1 - a) * self._state.expected_T + a * self._n
        # Online estimate of buy-fraction from signed flow (clipped to [0,1]).
        new_b = (self._signed_dollar / self._dollar + 1) / 2 if self._dollar > 0 else 0.5
        new_b = float(np.clip(new_b, 0.0, 1.0))
        self._state.expected_b_prob = (1 - a) * self._state.expected_b_prob + a * new_b
        self._state.expected_dollar = (
            (1 - a) * self._state.expected_dollar + a * (self._dollar / self._n)
        )
