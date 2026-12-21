"""Shared utilities for v1 strategies.

The big pattern: every strategy outputs a probability `p_model` and consults
the current Kalshi orderbook. A common helper converts that into an
OrderIntent via fractional Kelly bet sizing, applying our risk caps. This
keeps strategy code focused on alpha logic, not bet plumbing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from src.paper_trade.events import KalshiOrderbookUpdate, OrderIntent
from src.paper_trade.fill_model import KalshiFillModel
from src.paper_trade.positions import PositionBook
from src.risk.bet_sizing import contracts_from_fraction, fractional_kelly

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class OrderbookView:
    """Convenient accessors for best YES/NO bid/ask in cents."""

    yes_bid_cents: int | None
    yes_ask_cents: int | None
    no_bid_cents: int | None
    no_ask_cents: int | None

    @classmethod
    def from_update(cls, ob: KalshiOrderbookUpdate) -> "OrderbookView":
        # On Kalshi, "yes_levels" lists resting bids to BUY YES (so the YES bid
        # tape). The lowest YES ask is implied by the highest NO bid:
        # if someone offers NO at 60c they implicitly offer to sell YES at 40c.
        yes_bid = max((p for p, sz in ob.yes_levels if sz > 0), default=None)
        no_bid = max((p for p, sz in ob.no_levels if sz > 0), default=None)
        yes_ask = (100 - no_bid) if no_bid is not None else None
        no_ask = (100 - yes_bid) if yes_bid is not None else None
        return cls(yes_bid, yes_ask, no_bid, no_ask)

    @property
    def yes_mid_cents(self) -> float | None:
        if self.yes_bid_cents is None or self.yes_ask_cents is None:
            return None
        return (self.yes_bid_cents + self.yes_ask_cents) / 2.0


def _worst_case_fill_price(
    contracts: int, side: str, ob: KalshiOrderbookUpdate
) -> float | None:
    """Walk the orderbook to compute the worst-case (weighted-average) fill
    price for buying `contracts` of `side`, assuming we cross the spread.

    The cap leak observed on 2026-05-13 (max $11.02 on a $10 cap) came from
    sizing using `cross_price` (best ask), then having the taker fill walk
    multiple levels at progressively-worse prices. The realized exposure
    exceeded what the cap check authorized. This function gives a realistic
    worst-case estimate so the cap holds even after multi-level slippage.

    For maker fills (resting orders), there is no slippage - but using this
    function still produces correct (mildly conservative) sizing in that
    case. The cost of slight under-sizing is small; the benefit of the cap
    actually holding is significant for live capital deployment.

    Returns None if the orderbook lacks enough liquidity to fill the
    requested contracts at any reasonable price.
    """
    if side == "yes":
        # YES buy walks NO bids descending: highest NO bid = lowest YES ask
        levels = sorted(ob.no_levels, key=lambda l: -l[0])
        price_fn = lambda counter_price: 100 - counter_price
    else:
        # NO buy walks YES bids descending: highest YES bid = lowest NO ask
        levels = sorted(ob.yes_levels, key=lambda l: -l[0])
        price_fn = lambda counter_price: 100 - counter_price

    remaining = contracts
    total_cost = 0.0
    filled = 0
    for level_price, level_size in levels:
        if remaining <= 0:
            break
        if level_size <= 0:
            continue
        fill_price = price_fn(level_price)
        if fill_price <= 0 or fill_price >= 100:
            continue
        take = min(remaining, level_size)
        total_cost += fill_price * take
        filled += take
        remaining -= take

    if filled == 0:
        return None
    # If we couldn't fill all requested contracts, return the weighted avg
    # of what we COULD fill - it's the right worst-case for that smaller order.
    return total_cost / filled


def make_intent_from_probability(
    *,
    market_ticker: str,
    p_model: float,
    ob: KalshiOrderbookUpdate,
    bankroll_usd: float,
    kelly_fraction: float = 0.10,
    min_edge: float = 0.03,        # 3c minimum edge to clear fees + slippage
    max_fraction: float = 0.05,    # max 5% of bankroll per market
    reason: str = "",
    use_market_orders: bool = False,    # default False: limit orders, maker fees (v12 backtest assumption)
    positions: PositionBook | None = None,
    max_position_per_market_usd: float = 10.0,    # cap per-market exposure
    fill_model: KalshiFillModel | None = None,    # for resting-order accounting
    maker_offset_cents: int = 0,         # post this many cents BELOW the
                                          # best bid so the order is strictly non-crossable.
                                          # 0 = current behavior (post AT bid; may cross when
                                          # spread is 0). 1 = strict maker (lower fill rate but
                                          # no taker fills). Set explicitly from caller; default
                                          # 0 keeps existing behavior until v12_model opts in.
) -> OrderIntent | None:
    """Convert (p_model, orderbook) into an OrderIntent, or None to skip.

    Returns None if:
        - we can't derive a reasonable market price (no liquidity)
        - the bet sizer says skip (edge too small, fraction too small)
        - computed contract count is zero
        - existing position on the chosen side would breach max_position_per_market_usd
    """
    view = OrderbookView.from_update(ob)
    if view.yes_mid_cents is None:
        return None
    p_market = view.yes_mid_cents / 100.0

    decision = fractional_kelly(
        p_model=p_model,
        p_market_yes=p_market,
        kelly_fraction=kelly_fraction,
        min_edge=min_edge,
        max_fraction=max_fraction,
    )
    if not decision.is_trade:
        return None

    # Determine entry price.
    #   For MARKET orders: cross price (taker fee on the way in).
    #   For LIMIT (maker) orders: rest at best BID on the chosen side so we
    #     sit on the queue and earn maker fees when filled. The cross price
    #     is the worst-case price for sizing (used to compute contract count).
    #
    # maker_offset_cents:
    #   = 0 -> post AT the bid (current default). Tight-spread markets where
    #         yes_bid == yes_ask cause our limit to be "crossable" and we fill
    #         as TAKER at the ask, eating the spread + taker fees. The
    #         2026-05-12 paper run showed this taker subset is anti-selected:
    #         maker fills +19.6c/contract, taker fills -19.2c/contract.
    #   = 1 -> post 1c BELOW the bid. Strictly non-crossable in any normal
    #         market. Trade-off: lower fill rate (market has to come to us),
    #         higher fill quality (no adverse-selected taker fills).
    if decision.side == "yes":
        cross_price = view.yes_ask_cents
        rest_price_raw = view.yes_bid_cents
    else:
        cross_price = view.no_ask_cents
        rest_price_raw = view.no_bid_cents
    if cross_price is None or cross_price <= 0 or cross_price >= 100:
        return None
    if not use_market_orders:
        # Maker mode: need a valid bid to rest on. Apply the offset here.
        if rest_price_raw is None or rest_price_raw <= 0 or rest_price_raw >= 100:
            return None
        rest_price = rest_price_raw - int(maker_offset_cents)
        # After offset, rest_price must still be a valid Kalshi tick (1..99).
        # Skip the intent if the bid is too low to support the offset (e.g.,
        # bid=1, offset=1 -> rest_price=0).
        if rest_price <= 0 or rest_price >= 100:
            return None
    else:
        rest_price = rest_price_raw  # unused for market orders
    # Two-pass sizing to avoid cap leak from multi-level taker slippage.
    # PASS 1: optimistic estimate using cross_price (best ask). This tells us
    #         how many contracts we'd want at the best available price.
    # PASS 2: walk the orderbook for that contract count to get the realistic
    #         worst-case average fill price (accounts for slippage to deeper
    #         levels). Re-size against that conservative price.
    # PASS 3 (cap check below) also uses worst_case_price for the cap math.
    # Together this prevents the cap leak observed on 2026-05-13 (max $11.02
    # on $10 cap) by making sizing pessimistic about realized fill prices.
    contracts_initial = contracts_from_fraction(bankroll_usd, decision.fraction, cross_price)
    if contracts_initial <= 0:
        return None
    worst_case_price = _worst_case_fill_price(contracts_initial, decision.side, ob)
    if worst_case_price is None or worst_case_price <= 0 or worst_case_price >= 100:
        # No liquidity at any reasonable price - skip this signal.
        return None
    contracts = contracts_from_fraction(bankroll_usd, decision.fraction, worst_case_price)
    if contracts <= 0:
        return None

    # Enforce per-market position cap. Computed in dollars (per market TOTAL,
    # not per side):
    #   existing_filled_value_BOTH_SIDES + pending_resting_BOTH_SIDES + new_value <= cap.
    #
    # Two prior versions of this check leaked exposure:
    #   (a) pre-2026-05-10: didn't count resting orders -> stacked hundreds of
    #       unfilled limits, ~30x intended exposure.
    #   (b) 2026-05-10: counted resting orders but used PositionBook.get()
    #       which returns only the LARGER side. When v12's signal flipped
    #       mid-market, the opposite-side filled exposure was invisible and a
    #       fresh $10 of cap was authorized -> live cap leaked to $44 on a $10
    #       cap (2026-05-11 paper trade run).
    #
    # This version uses total_exposure_cents (both sides) for filled positions
    # AND sums pending across both sides for resting orders.
    cap_cents = max_position_per_market_usd * 100.0
    existing_value_cents = (
        positions.total_exposure_cents(market_ticker) if positions is not None else 0.0
    )
    pending_value_cents = 0.0
    if fill_model is not None:
        pending_value_cents = (
            fill_model.pending_value_cents(market_ticker, "yes")
            + fill_model.pending_value_cents(market_ticker, "no")
        )
    room_cents = cap_cents - existing_value_cents - pending_value_cents
    if room_cents <= 0:
        return None  # Already at/over per-market cap (filled + resting, both sides)
    # Use worst_case_price (walked orderbook) for the cap math. cross_price
    # would understate realized exposure when taker fills walk levels.
    proposed_value_cents = worst_case_price * contracts
    if proposed_value_cents > room_cents:
        # Reduce contracts to fit remaining cap room
        contracts = int(room_cents // worst_case_price)
        if contracts <= 0:
            return None

    return OrderIntent(
        market_ticker=market_ticker,
        side=decision.side,    # type: ignore[arg-type]
        action="buy",
        type_="market" if use_market_orders else "limit",
        contracts=contracts,
        # For limit orders, post at the best BID so we rest as a maker.
        # Falls back to cross_price as a safety if rest_price is missing.
        limit_price_cents=None if use_market_orders else (rest_price if rest_price is not None else cross_price),
        reason=reason or f"p_model={p_model:.3f} p_market={p_market:.3f} edge={decision.edge:+.3f}",
    )
