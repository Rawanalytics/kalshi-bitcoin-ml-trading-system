"""Verify bet-sizing math.

Hand-computed cases:
    p_model = 0.60, p_market_yes = 0.50
        edge = +0.10
        b = (1-0.5)/0.5 = 1
        kelly = (0.6*1 - 0.4) / 1 = 0.20
        fraction = 0.10 (kelly_fraction) * 0.20 = 0.020
"""

from __future__ import annotations

import pytest

from src.risk.bet_sizing import BetDecision, contracts_from_fraction, fractional_kelly


def test_positive_edge_buys_yes() -> None:
    d = fractional_kelly(p_model=0.60, p_market_yes=0.50, kelly_fraction=0.10, min_edge=0.05)
    assert d.side == "yes"
    assert d.kelly == pytest.approx(0.20, abs=1e-6)
    assert d.fraction == pytest.approx(0.020, abs=1e-6)


def test_negative_edge_buys_no() -> None:
    d = fractional_kelly(p_model=0.40, p_market_yes=0.50, kelly_fraction=0.10, min_edge=0.05)
    assert d.side == "no"
    assert d.fraction > 0


def test_small_edge_skips() -> None:
    d = fractional_kelly(p_model=0.51, p_market_yes=0.50, min_edge=0.02)
    assert d.is_trade is False
    assert d.fraction == 0.0


def test_max_fraction_caps_kelly() -> None:
    d = fractional_kelly(
        p_model=0.95, p_market_yes=0.50, kelly_fraction=1.0, max_fraction=0.05, min_edge=0.02
    )
    assert d.fraction == pytest.approx(0.05)


def test_contracts_from_fraction_basic() -> None:
    # $100 bankroll, 5% target = $5 risk. At 50c per contract, that's 10 contracts.
    n = contracts_from_fraction(100.0, 0.05, 50)
    assert n == 10


def test_contracts_from_fraction_rounds_down() -> None:
    # $100 * 5% = $5 / 7c per contract = 71.4 -> 71
    n = contracts_from_fraction(100.0, 0.05, 7)
    assert n == 71
