"""Random 50/50 strategy - null hypothesis baseline.

Every time a dollar bar closes, flip a coin and submit a 1-contract YES or NO
market order. This strategy MUST lose money over time (roughly equal to total
fees paid), establishing the floor any real strategy has to beat.

If a real strategy doesn't beat this baseline by a statistically significant
margin, we don't have edge - we have noise.

This implementation does NOT use bet sizing or fractional Kelly. It's
intentionally dumb so its expected loss is purely fee drag.
"""

from __future__ import annotations

import logging
import random

from src.paper_trade.events import (
    BTCBarClosed,
    KalshiOrderbookUpdate,
    OrderIntent,
)
from src.paper_trade.positions import PositionBook

log = logging.getLogger("strategy.random_50_50")


class Random5050:
    """Stateful so the random side is reproducible if a seed is supplied."""

    name = "random_50_50"

    def __init__(self, *, seed: int | None = None, contracts_per_bet: int = 1):
        self._rng = random.Random(seed)
        self._n = contracts_per_bet
        self._market_ticker: str | None = None

    def __call__(
        self,
        event: object,
        positions: PositionBook,
        latest_ob: KalshiOrderbookUpdate | None,
    ) -> list[OrderIntent]:
        # Cache the market ticker from any orderbook update we see.
        if isinstance(event, KalshiOrderbookUpdate):
            self._market_ticker = event.market_ticker
            return []
        # Only act on dollar-bar closes.
        if not isinstance(event, BTCBarClosed) or event.bar_kind != "dollar":
            return []
        if latest_ob is None or self._market_ticker is None:
            return []

        # To buy YES we need NO offers (cross NO bids). To buy NO we need YES offers.
        yes_buyable = any(sz > 0 for _, sz in latest_ob.no_levels)
        no_buyable = any(sz > 0 for _, sz in latest_ob.yes_levels)
        if yes_buyable and no_buyable:
            side = "yes" if self._rng.random() < 0.5 else "no"
        elif yes_buyable:
            side = "yes"
        elif no_buyable:
            side = "no"
        else:
            return []   # neither side fillable, skip this bar

        return [
            OrderIntent(
                market_ticker=self._market_ticker,
                side=side,        # type: ignore[arg-type]
                action="buy",
                type_="market",
                contracts=self._n,
                reason="random_50_50 baseline",
            )
        ]
