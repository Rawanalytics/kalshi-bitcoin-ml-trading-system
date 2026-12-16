"""Verify the position book: fills update averages, settlements compute PnL."""

from __future__ import annotations

import pandas as pd
import pytest

from src.paper_trade.events import Fill
from src.paper_trade.positions import PositionBook


def make_fill(side="yes", action="buy", contracts=1, price=50, fee=2, maker=False) -> Fill:
    return Fill(
        ts=pd.Timestamp("2026-04-30T20:00:00Z"),
        market_ticker="KXBTC15M-TEST",
        side=side,
        action=action,
        contracts=contracts,
        price_cents=price,
        fee_cents=fee,
        is_maker=maker,
    )


def test_buying_yes_grows_position() -> None:
    book = PositionBook()
    book.apply_fill(make_fill(contracts=10, price=40))
    snap = book.get("KXBTC15M-TEST")
    assert snap.side == "yes"
    assert snap.contracts == 10
    assert snap.avg_entry_price_cents == 40.0


def test_buying_yes_twice_averages_price() -> None:
    book = PositionBook()
    book.apply_fill(make_fill(contracts=10, price=40))
    book.apply_fill(make_fill(contracts=10, price=60))
    snap = book.get("KXBTC15M-TEST")
    assert snap.contracts == 20
    assert snap.avg_entry_price_cents == 50.0   # (10*40 + 10*60) / 20


def test_selling_realizes_pnl() -> None:
    book = PositionBook()
    book.apply_fill(make_fill(contracts=10, price=40))   # buy 10 @ 40c
    book.apply_fill(make_fill(action="sell", contracts=5, price=60))   # sell 5 @ 60c
    snap = book.get("KXBTC15M-TEST")
    assert snap.contracts == 5
    assert snap.realized_pnl_cents == 5 * (60 - 40)   # 100 cents


def test_settle_yes_pays_open_yes_contracts() -> None:
    book = PositionBook()
    book.apply_fill(make_fill(contracts=10, price=40))   # buy YES @ 40c, will pay $1 each if YES
    delta = book.settle_market("KXBTC15M-TEST", settled_yes=True)
    assert delta == 10 * (100 - 40)   # 600 cents
    snap = book.get("KXBTC15M-TEST")
    assert snap.contracts == 0


def test_settle_no_zero_pays_yes() -> None:
    book = PositionBook()
    book.apply_fill(make_fill(contracts=10, price=40))   # buy YES @ 40c
    delta = book.settle_market("KXBTC15M-TEST", settled_yes=False)
    assert delta == 10 * (0 - 40)   # -400 cents (lost the bet)


def test_settle_yes_loses_for_no_holders() -> None:
    book = PositionBook()
    book.apply_fill(make_fill(side="no", contracts=10, price=40))   # buy NO @ 40c
    delta = book.settle_market("KXBTC15M-TEST", settled_yes=True)
    # NO contracts pay 0 if settled YES; we paid 40c each.
    assert delta == 10 * (0 - 40)   # -400 cents


def test_mark_to_market_yes_position() -> None:
    book = PositionBook()
    book.apply_fill(make_fill(contracts=10, price=40))
    mtm = book.mark_to_market("KXBTC15M-TEST", midprice_cents=55.0)
    assert mtm == 10 * (55 - 40)   # +150 cents unrealized


def test_fees_accumulate() -> None:
    book = PositionBook()
    book.apply_fill(make_fill(contracts=10, price=50, fee=20))
    book.apply_fill(make_fill(contracts=10, price=50, fee=20))
    assert book.total_fees_cents() == 40
