"""Mean-reversion strategy: fade large BTC moves.

Logic:
    - Track recent K dollar-bar closes; compute rolling mean and stdev.
    - When current price deviates more than k_sigma from the rolling mean:
        - Compute p_model leaning AGAINST the deviation.
        - Submit fractional-Kelly bet through the helper.

Thesis: at the 15-min horizon, large random walks tend to revert. If true,
fading large moves should outperform random. If BTC at 15-min is mostly
trend-driven, this loses to the momentum strategy. We test both.
"""

from __future__ import annotations

import logging
from collections import deque

import numpy as np

from src.paper_trade.events import (
    BTCBarClosed,
    KalshiOrderbookUpdate,
    OrderIntent,
)
from src.paper_trade.positions import PositionBook
from src.strategies.helpers import make_intent_from_probability

log = logging.getLogger("strategy.mean_reversion")


class MeanReversion:
    name = "mean_reversion"

    def __init__(
        self,
        *,
        window: int = 20,                 # rolling lookback
        k_sigma: float = 1.5,             # threshold to fire
        alpha: float = 0.1,               # probability lean per sigma
        bankroll_usd: float = 100.0,
        kelly_fraction: float = 0.10,
        min_edge: float = 0.03,
        max_fraction: float = 0.05,
    ):
        self._window = window
        self._k_sigma = k_sigma
        self._alpha = alpha
        self._bankroll = bankroll_usd
        self._kelly_fraction = kelly_fraction
        self._min_edge = min_edge
        self._max_fraction = max_fraction
        self._closes: deque[float] = deque(maxlen=window)
        self._market_ticker: str | None = None

    def __call__(
        self,
        event: object,
        positions: PositionBook,
        latest_ob: KalshiOrderbookUpdate | None,
    ) -> list[OrderIntent]:
        if isinstance(event, KalshiOrderbookUpdate):
            self._market_ticker = event.market_ticker
            return []
        if not isinstance(event, BTCBarClosed) or event.bar_kind != "dollar":
            return []
        if latest_ob is None or self._market_ticker is None:
            return []

        self._closes.append(event.close)
        if len(self._closes) < self._window:
            return []

        arr = np.fromiter(self._closes, dtype=float)
        mu = arr.mean()
        sigma = arr.std(ddof=1)
        if sigma <= 0:
            return []
        z = (event.close - mu) / sigma
        if abs(z) < self._k_sigma:
            return []

        # Lean opposite to z
        p_model = float(np.clip(0.5 - self._alpha * z, 0.05, 0.95))

        intent = make_intent_from_probability(
            market_ticker=self._market_ticker,
            p_model=p_model,
            ob=latest_ob,
            bankroll_usd=self._bankroll,
            kelly_fraction=self._kelly_fraction,
            min_edge=self._min_edge,
            max_fraction=self._max_fraction,
            reason=f"mr z={z:+.2f} p_model={p_model:.3f}",
        )
        return [intent] if intent is not None else []
