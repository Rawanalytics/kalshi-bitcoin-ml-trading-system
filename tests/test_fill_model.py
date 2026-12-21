"""Verify the Kalshi fill model: fees, market-order book-walking, limit-order capping."""

from __future__ import annotations

import pandas as pd
import pytest

from src.paper_trade.events import KalshiOrderbookUpdate, OrderIntent
from src.paper_trade.fill_model import KalshiFillModel, kalshi_fee_cents


# --- fee math ---------------------------------------------------------------


def test_taker_fee_at_50c() -> None:
    # taker rate * 100 * 0.5 * 0.5 = 0.07 * 100 * 0.25 = 1.75 -> ceil to 2
    assert kalshi_fee_cents(50, is_maker=False) == 2


def test_maker_fee_at_50c() -> None:
    # 0.0175 * 100 * 0.25 = 0.4375 -> ceil to 1
    assert kalshi_fee_cents(50, is_maker=True) == 1


def test_fee_is_zero_at_extremes() -> None:
    assert kalshi_fee_cents(0, is_maker=False) == 0
    assert kalshi_fee_cents(100, is_maker=False) == 0


def test_fee_decreases_far_from_50c() -> None:
    f50 = kalshi_fee_cents(50, is_maker=False)
    f10 = kalshi_fee_cents(10, is_maker=False)
    f90 = kalshi_fee_cents(90, is_maker=False)
    assert f50 >= f10
    assert f50 >= f90


# --- fill model: market orders ---------------------------------------------


def make_ob(yes_levels=None, no_levels=None) -> KalshiOrderbookUpdate:
    return KalshiOrderbookUpdate(
        ts=pd.Timestamp("2026-04-30T20:00:00Z"),
        market_ticker="KXBTC15M-TEST",
        yes_levels=yes_levels or [],
        no_levels=no_levels or [],
    )


def test_market_buy_yes_walks_no_bids() -> None:
    """To BUY YES at market, we cross NO bids. Highest NO bid = lowest YES ask."""
    fm = KalshiFillModel()
    # NO bids at 60c -> YES sellable at 40c. We want to BUY YES at the cheapest YES ask = 40c.
    ob = make_ob(no_levels=[(60, 5), (55, 10)])
    intent = OrderIntent(
        market_ticker="KXBTC15M-TEST", side="yes", action="buy",
        type_="market", contracts=3,
    )
    result = fm.fill(intent, ob, pd.Timestamp("2026-04-30T20:00:00Z"))
    assert result.unfilled_contracts == 0
    assert len(result.fills) == 1
    assert result.fills[0].price_cents == 40   # 100 - 60
    assert result.fills[0].contracts == 3
    assert result.fills[0].is_maker is False
    # taker fee at 40c: 0.07 * 100 * 0.4 * 0.6 = 1.68 -> ceil 2 per contract * 3 = 6
    assert result.fills[0].fee_cents == 6


def test_market_order_walks_multiple_levels() -> None:
    fm = KalshiFillModel()
    ob = make_ob(no_levels=[(60, 2), (55, 10)])  # cheapest YES asks: 40c x 2, then 45c x 10
    intent = OrderIntent(
        market_ticker="KXBTC15M-TEST", side="yes", action="buy",
        type_="market", contracts=5,
    )
    result = fm.fill(intent, ob, pd.Timestamp("2026-04-30T20:00:00Z"))
    assert result.unfilled_contracts == 0
    assert len(result.fills) == 2
    assert result.fills[0].price_cents == 40
    assert result.fills[0].contracts == 2
    assert result.fills[1].price_cents == 45
    assert result.fills[1].contracts == 3


def test_partial_fill_when_book_too_thin() -> None:
    fm = KalshiFillModel()
    ob = make_ob(no_levels=[(60, 1)])  # only 1 contract available
    intent = OrderIntent(
        market_ticker="KXBTC15M-TEST", side="yes", action="buy",
        type_="market", contracts=10,
    )
    result = fm.fill(intent, ob, pd.Timestamp("2026-04-30T20:00:00Z"))
    assert sum(f.contracts for f in result.fills) == 1
    assert result.unfilled_contracts == 9


def test_no_orderbook_returns_full_unfilled() -> None:
    fm = KalshiFillModel()
    intent = OrderIntent(
        market_ticker="KXBTC15M-TEST", side="yes", action="buy",
        type_="market", contracts=5,
    )
    result = fm.fill(intent, None, pd.Timestamp("2026-04-30T20:00:00Z"))
    assert result.unfilled_contracts == 5
    assert result.fills == []


# --- fill model: limit orders ----------------------------------------------


def test_limit_buy_above_ask_crosses() -> None:
    """Limit buy YES at 50c with YES ask at 40c: marketable, fills at 40c."""
    fm = KalshiFillModel()
    ob = make_ob(no_levels=[(60, 3)])  # YES ask = 40c
    intent = OrderIntent(
        market_ticker="KXBTC15M-TEST", side="yes", action="buy",
        type_="limit", contracts=3, limit_price_cents=50,
    )
    result = fm.fill(intent, ob, pd.Timestamp("2026-04-30T20:00:00Z"))
    assert result.unfilled_contracts == 0
    assert result.fills[0].price_cents == 40


def test_limit_buy_below_ask_does_not_fill() -> None:
    """Limit buy YES at 30c when YES ask is 40c: not marketable, no fills."""
    fm = KalshiFillModel()
    ob = make_ob(no_levels=[(60, 3)])  # YES ask = 40c
    intent = OrderIntent(
        market_ticker="KXBTC15M-TEST", side="yes", action="buy",
        type_="limit", contracts=3, limit_price_cents=30,
    )
    result = fm.fill(intent, ob, pd.Timestamp("2026-04-30T20:00:00Z"))
    assert result.unfilled_contracts == 3
    assert result.fills == []
