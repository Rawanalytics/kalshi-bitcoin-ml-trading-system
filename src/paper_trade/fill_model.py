"""Convert OrderIntent + current Kalshi orderbook into one or more Fills.

Two execution paths:

MARKET orders (taker):
    Walk the orderbook starting from best counterparty quote. For YES BUY,
    we lift offers on the YES ask side, paying the ask price. We take from
    each level until either our `contracts` is exhausted or the book is.
    Each filled contract pays the taker fee.

LIMIT orders (maker by default):
    For now, simple model: if our limit price is at or better than the
    crossing price of the existing book, we cross and pay taker fees on the
    crossed portion. If our limit rests inside or behind the spread, we
    don't fill yet - we'd need queue-position simulation to do that
    properly. The engine will keep the resting order around and re-evaluate
    on each new orderbook snapshot.

Kalshi fee formulas (per contract, in cents, not rounded here):
    taker = 0.07   * 100 * P_dollars * (1 - P_dollars)
    maker = 0.0175 * 100 * P_dollars * (1 - P_dollars)

    where P_dollars = price_cents / 100 in [0.01, 0.99].
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import timedelta

import pandas as pd

from src.paper_trade.events import Fill, KalshiOrderbookUpdate, KalshiTrade, OrderIntent


def kalshi_fee_cents(price_cents: int, *, is_maker: bool) -> float:
    """Per-contract Kalshi fee in cents (FLOAT - sub-cent precision).

    Real Kalshi fees are sub-cent at low/high prices (e.g. taker at p=0.06
    is 0.395c, maker at p=0.5 is 0.4375c). The rounded-up integer version that
    was here previously inflated low-price fees by 2.5x and invalidated paper
    PnL vs v12 backtest (which used the float formula). Returns float; SQL
    schema fee_cents is REAL to preserve precision in the trade log.
    """
    if price_cents <= 0 or price_cents >= 100:
        return 0.0
    p = price_cents / 100.0
    rate = 0.0175 if is_maker else 0.07
    return float(rate * 100 * p * (1 - p))   # 100 because contract notional is $1


@dataclass(frozen=True)
class FillModelResult:
    fills: list[Fill]
    unfilled_contracts: int
    rejection_reason: str | None = None


@dataclass
class _RestingOrder:
    """A limit order resting on the simulated book waiting to fill."""
    intent: OrderIntent
    submit_ts: pd.Timestamp
    rest_price: int                # YES price equiv at which we sit on queue
    remaining_contracts: int       # contracts still to fill
    queue_ahead: int               # contracts that must trade ahead of us before we fill
    is_buy_yes: bool               # True if buying YES, False if buying NO


class KalshiFillModel:
    """Fill simulator with maker-fill support via resting orders.

    State:
        _resting: per-market list of resting limit orders. Each tracks a
                  queue_ahead counter. When KalshiTrade events print at the
                  resting price, queue_ahead decrements; once it hits zero,
                  excess trade volume fills our resting order at MAKER fee.

    Two entry points:
        fill(intent, ob, ts):       called on a new OrderIntent. Crossable
                                    limits AND market orders fill immediately
                                    at TAKER fee. Non-crossable limits become
                                    resting orders and return zero fills.
        on_kalshi_trade(trade, ts): called by engine on each KalshiTrade event.
                                    Returns any fills that resulted from the
                                    trade hitting our resting orders.
        on_orderbook_update(ob, ts): called on each orderbook update - used to
                                    expire stale resting orders if market moved
                                    significantly away from our price.
    """

    RESTING_ORDER_TTL_SEC = 60.0       # cancel resting orders this old
    QUEUE_AHEAD_FRACTION = 1.0         # assume back-of-queue (full level size ahead)

    def __init__(self) -> None:
        self._resting: list[_RestingOrder] = []

    def fill(
        self,
        intent: OrderIntent,
        ob: KalshiOrderbookUpdate | None,
        ts: pd.Timestamp,
    ) -> FillModelResult:
        if intent.contracts <= 0:
            return FillModelResult([], 0, "non-positive contracts")
        if ob is None:
            return FillModelResult([], intent.contracts, "no orderbook yet")
        if intent.market_ticker != ob.market_ticker:
            return FillModelResult([], intent.contracts, "orderbook ticker mismatch")

        if intent.type_ == "market":
            return self._fill_market(intent, ob, ts)
        elif intent.type_ == "limit":
            return self._fill_limit(intent, ob, ts)
        return FillModelResult([], intent.contracts, f"unknown order type {intent.type_}")

    # --- maker resting-order machinery --------------------------------------

    def on_kalshi_trade(self, trade: KalshiTrade, ts: pd.Timestamp) -> list[Fill]:
        """Try to fill any resting orders whose price level was crossed by this trade.

        Logic:
            For a resting YES BUY at rest_price R: a trade at yes_price <= R
            means someone sold YES at our level or better - they could have
            hit us. Decrement queue_ahead; if queue clears, fill us with the
            remaining trade volume (or our remaining contracts, whichever
            is smaller).
        """
        out: list[Fill] = []
        if not self._resting:
            return out

        trade_price = int(trade.yes_price)
        trade_size = int(trade.count)

        # Pre-filter to this market
        for ro in list(self._resting):
            if ro.intent.market_ticker != trade.market_ticker:
                continue
            if ro.remaining_contracts <= 0:
                self._resting.remove(ro)
                continue

            # Did this trade reach our level?
            #   YES BUY at R: we sit on YES bid at R. A trade at yes_price <= R
            #     means someone sold YES at our price or better -> could fill us.
            #   NO BUY at R (where R is the YES-equivalent rest price for
            #     converting NO bids): we sit on NO bid at (100 - R). A trade
            #     at yes_price >= R means someone sold NO at our price or better.
            crosses = False
            if ro.is_buy_yes:
                crosses = trade_price <= ro.rest_price
            else:
                crosses = trade_price >= ro.rest_price

            if not crosses:
                continue

            # Consume queue ahead first, then us
            consume = trade_size
            if consume <= ro.queue_ahead:
                ro.queue_ahead -= consume
                continue   # didn't reach us yet
            consume -= ro.queue_ahead
            ro.queue_ahead = 0
            my_fill = min(consume, ro.remaining_contracts)
            if my_fill > 0:
                fill_price = ro.rest_price if ro.is_buy_yes else (100 - ro.rest_price)
                fee_per_contract = kalshi_fee_cents(fill_price, is_maker=True)
                out.append(Fill(
                    ts=ts,
                    market_ticker=ro.intent.market_ticker,
                    side=ro.intent.side,
                    action=ro.intent.action,
                    contracts=my_fill,
                    price_cents=fill_price,
                    fee_cents=fee_per_contract * my_fill,
                    is_maker=True,
                    intent_reason=ro.intent.reason,
                ))
                ro.remaining_contracts -= my_fill
                if ro.remaining_contracts <= 0:
                    self._resting.remove(ro)
        return out

    def on_orderbook_update(self, ob: KalshiOrderbookUpdate, ts: pd.Timestamp) -> list[Fill]:
        """Expire resting orders older than TTL_SEC. Returns any fills (none in
        current implementation but kept for symmetry)."""
        if not self._resting:
            return []
        cutoff = ts - timedelta(seconds=self.RESTING_ORDER_TTL_SEC)
        before = len(self._resting)
        self._resting = [r for r in self._resting if r.submit_ts > cutoff]
        # No fills generated by orderbook updates in current model
        return []

    def n_resting_orders(self) -> int:
        return len(self._resting)

    def pending_value_cents(self, market_ticker: str, side: str) -> float:
        """Total dollar-value (in cents) of resting orders for this market+side.

        Used by the position cap to prevent unbounded order stacking. Without
        this, each new intent sees PositionBook.contracts=0 (because resting
        orders haven't filled yet) and adds another $10 worth of orders.
        Hundreds of resting orders accumulate -> massive unintended exposure.

        Returns the sum of (rest_price x remaining_contracts) for all resting
        orders matching the given market+side, in cents.
        """
        total = 0.0
        for ro in self._resting:
            if ro.intent.market_ticker != market_ticker:
                continue
            if ro.intent.side != side:
                continue
            if ro.remaining_contracts <= 0:
                continue
            # rest_price is in YES-equivalent cents for both sides
            entry_price = ro.rest_price if ro.is_buy_yes else (100 - ro.rest_price)
            total += float(entry_price * ro.remaining_contracts)
        return total

    # --- market orders ------------------------------------------------------

    def _fill_market(
        self, intent: OrderIntent, ob: KalshiOrderbookUpdate, ts: pd.Timestamp
    ) -> FillModelResult:
        # Kalshi orderbooks: yes_levels and no_levels are resting BIDS, as
        # (price, size). A NO bid at p is a YES ask at 100 - p, and the other
        # way around. So to buy YES at market, take the NO bids from the
        # highest down, and to sell YES, hit the YES bids from the highest down.
        # NO orders are the mirror image.
        if intent.action == "buy":
            if intent.side == "yes":
                # highest NO bid = lowest YES ask
                levels = sorted(ob.no_levels, key=lambda l: -l[0])
                price_fn = lambda no_price: 100 - no_price
            else:  # buy NO
                levels = sorted(ob.yes_levels, key=lambda l: -l[0])
                price_fn = lambda yes_price: 100 - yes_price
        else:  # sell
            if intent.side == "yes":
                levels = sorted(ob.yes_levels, key=lambda l: -l[0])
                price_fn = lambda yes_price: yes_price
            else:  # sell NO
                levels = sorted(ob.no_levels, key=lambda l: -l[0])
                price_fn = lambda no_price: no_price

        remaining = intent.contracts
        fills: list[Fill] = []
        for level_price_cents, level_size in levels:
            if remaining <= 0:
                break
            if level_size <= 0:
                continue
            take = min(remaining, level_size)
            fill_price = price_fn(level_price_cents)
            if fill_price <= 0 or fill_price >= 100:
                continue   # never fill at degenerate prices
            fee = kalshi_fee_cents(fill_price, is_maker=False) * take
            fills.append(
                Fill(
                    ts=ts,
                    market_ticker=intent.market_ticker,
                    side=intent.side,
                    action=intent.action,
                    contracts=take,
                    price_cents=fill_price,
                    fee_cents=fee,
                    is_maker=False,
                    intent_reason=intent.reason,
                )
            )
            remaining -= take

        return FillModelResult(
            fills=fills,
            unfilled_contracts=remaining,
            rejection_reason=None if fills else "no liquidity",
        )

    # --- limit orders -------------------------------------------------------

    def _fill_limit(
        self, intent: OrderIntent, ob: KalshiOrderbookUpdate, ts: pd.Timestamp
    ) -> FillModelResult:
        """Limit orders: cross immediately if marketable, else REST as a maker
        and wait for trades to cross our level.

        Crossable: limit price is at or beyond the best counter-quote, so we
        cross immediately at TAKER fee (matches market-order behavior).
        Non-crossable: REST the order. Subsequent KalshiTrade events trigger
        fills at MAKER fee (via on_kalshi_trade).
        """
        if intent.limit_price_cents is None:
            return FillModelResult([], intent.contracts, "limit order missing price")

        limit = int(intent.limit_price_cents)

        # Determine the best counter-side price (the price we'd pay if we crossed now).
        # YES BUY: best ask in YES space = 100 - max NO bid
        # NO BUY:  best ask in NO space  = 100 - max YES bid
        if intent.action == "buy" and intent.side == "yes":
            no_bids = [p for p, sz in ob.no_levels if sz > 0]
            best_ask = (100 - max(no_bids)) if no_bids else None
        elif intent.action == "buy" and intent.side == "no":
            yes_bids = [p for p, sz in ob.yes_levels if sz > 0]
            best_ask = (100 - max(yes_bids)) if yes_bids else None
        else:
            # Sell side - fall back to old market behavior for now
            return self._fill_market(intent, ob, ts)

        if best_ask is None:
            return FillModelResult([], intent.contracts, "no counter-side liquidity")

        # Crossable: limit >= best ask
        if limit >= best_ask:
            return self._fill_market(intent, ob, ts)

        # Non-crossable -> REST as maker. Compute queue-ahead from existing
        # book size at our price level.
        if intent.side == "yes":
            # Resting on YES bids at price `limit`. Queue ahead = size at that level.
            level_size = sum(sz for p, sz in ob.yes_levels if p == limit and sz > 0)
            is_buy_yes = True
            rest_price = limit
        else:
            # NO buy. Helper passed `limit` in NO cents (e.g., 13 when NO bid = 13c).
            # The orderbook level list `ob.no_levels` is also in NO cents, so look
            # up size at p == limit directly.
            #
            # IMPORTANT: rest_price is stored in YES-EQUIVALENT cents so that the
            # consumer logic in on_kalshi_trade can compare directly against the
            # trade's yes_price (which arrives in YES cents). For a NO buy at
            # NO=13c, the YES-equivalent is 87c. A trade printing at yes_price>=87
            # means someone sold NO at <=13c -> they could have hit our 13c bid.
            # fill_price is then computed as 100 - rest_price = 100 - 87 = 13, the
            # NO price we wanted. This convention matches the comment block in
            # on_kalshi_trade.
            #
            # Bug fix 2026-05-11: the previous version had `no_bid_price = 100 -
            # limit` and `rest_price = limit`, which (a) looked up size at the
            # wrong level (e.g., p=87 when NO bid was at 13), and (b) caused
            # on_kalshi_trade to compare yes_price>=13 (matching ~every trade)
            # and compute fill_price=100-13=87 (paying 6x intended price). On the
            # 2026-05-11 paper run this produced a maker mean PnL of -51c/contract
            # that was almost entirely a simulator artifact, not adverse selection.
            level_size = sum(sz for p, sz in ob.no_levels if p == limit and sz > 0)
            is_buy_yes = False
            rest_price = 100 - limit   # YES-equivalent (matches consumer logic + fill_price calc)

        queue_ahead = int(round(level_size * self.QUEUE_AHEAD_FRACTION))

        self._resting.append(_RestingOrder(
            intent=intent,
            submit_ts=ts,
            rest_price=rest_price,
            remaining_contracts=intent.contracts,
            queue_ahead=queue_ahead,
            is_buy_yes=is_buy_yes,
        ))
        return FillModelResult(
            fills=[],
            unfilled_contracts=intent.contracts,
            rejection_reason=None,
        )
