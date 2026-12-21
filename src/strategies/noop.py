"""V0 strategy: noop. Logs events, places no orders.

Used to verify the engine plumbing end-to-end without any trading logic.
If you see Kalshi orderbook updates and BTC bars flowing through the logs
without errors, the engine works.
"""

from __future__ import annotations

import logging

from src.paper_trade.events import (
    BTCBarClosed,
    BTCTick,
    KalshiOrderbookUpdate,
    OrderIntent,
)
from src.paper_trade.positions import PositionBook

log = logging.getLogger("strategy.noop")


def noop_strategy(
    event: object,
    positions: PositionBook,
    latest_ob: KalshiOrderbookUpdate | None,
) -> list[OrderIntent]:
    if isinstance(event, BTCBarClosed):
        log.info("BAR-%s: %s -> %s O=%.2f C=%.2f n=%d",
                 event.bar_kind, event.open_ts, event.close_ts,
                 event.open, event.close, event.n_ticks)
    elif isinstance(event, KalshiOrderbookUpdate):
        best_yes = event.yes_levels[0] if event.yes_levels else None
        best_no = event.no_levels[0] if event.no_levels else None
        log.info("KALSHI %s: yes_top=%s no_top=%s",
                 event.market_ticker, best_yes, best_no)
    return []
