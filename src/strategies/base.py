"""Strategy interface contract.

Every strategy receives:
    - the latest market snapshot (orderbook, last trade, time-to-expiry)
    - the latest BTC price snapshot (BRTI estimate or proxy)
    - the bot's current position in this market

and returns zero or more OrderIntent objects describing what the bot wants to do.

The paper-trade and live engines are the things that actually translate intents
into Kalshi REST calls (or simulated fills). The strategy itself is pure: same
inputs in -> same outputs out, no I/O. This makes strategies trivially testable
and replayable on historical data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class MarketSnapshot:
    ticker: str
    yes_bid: int            # cents, 1-99
    yes_ask: int            # cents, 1-99
    last_trade_yes: int | None
    seconds_to_expiry: float
    strike_price_usd: float
    spot_btc_estimate: float  # our best estimate of current BRTI value in USD


@dataclass(frozen=True)
class Position:
    ticker: str
    side: str               # 'yes' or 'no'
    contracts: int
    avg_entry_price_cents: int


@dataclass(frozen=True)
class OrderIntent:
    side: str               # 'yes' or 'no'
    action: str             # 'buy' or 'sell'
    type_: str              # 'limit' or 'market'
    contracts: int
    limit_price_cents: int | None  # None for market orders
    reason: str             # human-readable for logs ("model_prob=0.62 vs market 0.50")


class Strategy(Protocol):
    """Pure-function strategy interface."""

    name: str

    def on_snapshot(
        self,
        snapshot: MarketSnapshot,
        position: Position | None,
        bankroll_usd: float,
    ) -> list[OrderIntent]: ...
