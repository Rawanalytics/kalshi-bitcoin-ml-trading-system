"""Event types flowing through the paper-trading engine.

Everything the engine cares about - Kalshi orderbook updates, BTC ticks,
strategy decisions, fills - is represented as a typed event. The engine
fans events out to subscribers (positions tracker, strategy, trade log).

Keeping events as plain dataclasses makes the engine trivially replayable:
record an event stream, replay it offline, get the same trades back.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd


# --- inbound (from data feeds) ----------------------------------------------


@dataclass(frozen=True)
class KalshiOrderbookUpdate:
    """Snapshot or delta of a Kalshi market's orderbook."""

    ts: pd.Timestamp
    market_ticker: str
    yes_levels: list[tuple[int, int]]   # [(price_cents, contracts), ...] descending price
    no_levels: list[tuple[int, int]]    # same, but for the NO side


@dataclass(frozen=True)
class KalshiTrade:
    """A live trade print from the Kalshi WS 'trade' channel.

    Fields:
        ts:           when the engine received the trade
        market_ticker: market the trade happened on
        yes_price:    yes-side price in cents (integer 0-100)
        count:        contracts traded
        signed_count: +count if taker bought YES, -count if taker bought NO
        taker_side:   'yes' or 'no'
    """

    ts: pd.Timestamp
    market_ticker: str
    yes_price: int
    count: int
    signed_count: int
    taker_side: str


@dataclass(frozen=True)
class KalshiMarketSnapshot:
    """Periodic snapshot of static-ish market info (strike, expiry, status)."""

    ts: pd.Timestamp
    market_ticker: str
    status: str                # 'open', 'closed', 'settled', etc.
    expiration_time: pd.Timestamp
    strike_price_usd: float | None     # may be unknown until first orderbook



@dataclass(frozen=True)
class BTCTick:
    """A Coinbase BTC trade. Pass-through of CoinbaseTrade fields."""

    ts: pd.Timestamp
    price: float
    size: float
    side: int


@dataclass(frozen=True)
class BTCBarClosed:
    """A dollar bar just closed (or a DIB). Carries the bar payload."""

    bar_kind: Literal["dollar", "imbalance"]
    open_ts: pd.Timestamp
    close_ts: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float
    dollar_volume: float
    n_ticks: int
    signed_dollar_flow: float = 0.0


# --- outbound (from strategy) -----------------------------------------------


@dataclass(frozen=True)
class OrderIntent:
    """Strategy's request to place an order. Engine routes to fill_model."""

    market_ticker: str
    side: Literal["yes", "no"]
    action: Literal["buy", "sell"]
    type_: Literal["limit", "market"]
    contracts: int
    limit_price_cents: int | None = None    # required for type_='limit'
    reason: str = ""                         # human-readable, for logs


# --- internal (from fill_model + position tracker) --------------------------


@dataclass(frozen=True)
class Fill:
    """A simulated execution. The trade log persists these."""

    ts: pd.Timestamp
    market_ticker: str
    side: Literal["yes", "no"]
    action: Literal["buy", "sell"]
    contracts: int
    price_cents: int
    fee_cents: float       # FLOAT - preserve sub-cent fee precision (real Kalshi fees are 0.4c at p=0.06 etc)
    is_maker: bool
    intent_reason: str = ""


@dataclass(frozen=True)
class PositionSnapshot:
    """Read-only view of a position at a point in time."""

    market_ticker: str
    side: Literal["yes", "no"] | None
    contracts: int
    avg_entry_price_cents: float
    realized_pnl_cents: int
    unrealized_pnl_cents: int     # mark-to-market vs current midprice
