"""Momentum strategy: bet in the direction of recent BTC moves, triggered by CUSUM.

Logic:
    - Maintain a CUSUM filter on dollar-bar close prices.
    - When the filter fires (price has moved h cents in either direction since last reset):
        - Compute p_model = 0.5 + alpha * sign(move) * |move| / move_normalizer
            (clipped to [0.05, 0.95])
        - Compare to current Kalshi YES midprice.
        - Bet via fractional Kelly when |edge| > min_edge.

This is a simple, theoretically motivated baseline. The thesis is that recent
BTC momentum at the moment of a CUSUM-triggered "informed move" persists at
least until the 15-min market settles. If it does, we'll see edge over the
random baseline. If not, the model is wrong and we revisit.
"""

from __future__ import annotations

import logging
from collections import deque

import numpy as np
import pandas as pd

from src.paper_trade.events import (
    BTCBarClosed,
    KalshiOrderbookUpdate,
    OrderIntent,
)
from src.paper_trade.positions import PositionBook
from src.strategies.helpers import OrderbookView, make_intent_from_probability

log = logging.getLogger("strategy.momentum_cusum")


class MomentumCusum:
    name = "momentum_cusum"

    def __init__(
        self,
        *,
        h: float = 0.001,                 # CUSUM threshold in log-return units (~10 bps)
        alpha: float = 4.0,               # how strongly to lean from 0.5 per unit move
        bankroll_usd: float = 100.0,
        kelly_fraction: float = 0.10,
        min_edge: float = 0.03,
        max_fraction: float = 0.05,
        bar_lookback: int = 8,            # consider only the last N dollar bars for CUSUM
    ):
        self._h = h
        self._alpha = alpha
        self._bankroll = bankroll_usd
        self._kelly_fraction = kelly_fraction
        self._min_edge = min_edge
        self._max_fraction = max_fraction
        self._closes: deque[float] = deque(maxlen=bar_lookback + 1)
        self._s_pos = 0.0
        self._s_neg = 0.0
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

        # Append close, update CUSUM
        self._closes.append(event.close)
        if len(self._closes) < 2:
            return []
        log_ret = float(np.log(self._closes[-1]) - np.log(self._closes[-2]))
        self._s_pos = max(0.0, self._s_pos + log_ret)
        self._s_neg = min(0.0, self._s_neg + log_ret)

        fired_up = self._s_pos > self._h
        fired_down = self._s_neg < -self._h
        if not (fired_up or fired_down):
            return []

        # Compute p_model
        if fired_up:
            move = self._s_pos
            self._s_pos = 0.0
        else:
            move = self._s_neg
            self._s_neg = 0.0

        # Map move size to a probability lean
        p_model = float(np.clip(0.5 + self._alpha * move, 0.05, 0.95))

        intent = make_intent_from_probability(
            market_ticker=self._market_ticker,
            p_model=p_model,
            ob=latest_ob,
            bankroll_usd=self._bankroll,
            kelly_fraction=self._kelly_fraction,
            min_edge=self._min_edge,
            max_fraction=self._max_fraction,
            reason=f"cusum move={move:+.4f} p_model={p_model:.3f}",
        )
        return [intent] if intent is not None else []
