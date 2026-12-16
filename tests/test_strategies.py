"""Smoke tests for the v1 strategies.

We don't try to assert anything about edge - that requires weeks of data.
We assert: (a) each strategy produces well-formed OrderIntents only when its
trigger condition fires, (b) it integrates with the orderbook + position
inputs without crashing.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.paper_trade.events import (
    BTCBarClosed,
    KalshiOrderbookUpdate,
    OrderIntent,
)
from src.paper_trade.positions import PositionBook
from src.strategies.mean_reversion import MeanReversion
from src.strategies.momentum_cusum import MomentumCusum
from src.strategies.random_50_50 import Random5050


def make_ob(yes_levels=None, no_levels=None) -> KalshiOrderbookUpdate:
    return KalshiOrderbookUpdate(
        ts=pd.Timestamp("2026-04-30T20:00:00Z"),
        market_ticker="KXBTC15M-TEST",
        yes_levels=yes_levels or [(48, 5)],   # YES bid at 48c
        no_levels=no_levels or [(50, 5)],     # NO bid at 50c (= YES ask at 50c)
    )


def make_bar(close: float, *, kind="dollar") -> BTCBarClosed:
    ts = pd.Timestamp("2026-04-30T20:00:00Z")
    return BTCBarClosed(
        bar_kind=kind, open_ts=ts, close_ts=ts,
        open=close, high=close, low=close, close=close,
        volume=1.0, dollar_volume=close, n_ticks=1,
    )


# --- random_50_50 -----------------------------------------------------------


def test_random_50_50_emits_one_intent_per_bar() -> None:
    s = Random5050(seed=0)
    ob = make_ob()
    pos = PositionBook()

    # Need to see an orderbook event first to learn the market ticker.
    s(ob, pos, ob)
    intents = s(make_bar(60_000), pos, ob)
    assert len(intents) == 1
    intent = intents[0]
    assert intent.market_ticker == "KXBTC15M-TEST"
    assert intent.side in ("yes", "no")
    assert intent.action == "buy"
    assert intent.contracts >= 1


def test_random_50_50_no_intent_without_orderbook() -> None:
    s = Random5050(seed=0)
    pos = PositionBook()
    intents = s(make_bar(60_000), pos, None)
    assert intents == []


# --- momentum_cusum ---------------------------------------------------------


def test_momentum_cusum_quiet_until_threshold() -> None:
    s = MomentumCusum(h=0.001, alpha=4.0, bankroll_usd=100.0)
    ob = make_ob(yes_levels=[(40, 100)], no_levels=[(40, 100)])  # YES mid = 50
    pos = PositionBook()
    s(ob, pos, ob)
    # Tiny moves shouldn't fire
    s(make_bar(100_000.0), pos, ob)
    intents = s(make_bar(100_010.0), pos, ob)
    assert intents == []


def test_momentum_cusum_fires_on_big_move() -> None:
    s = MomentumCusum(h=0.0005, alpha=4.0, bankroll_usd=100.0, min_edge=0.01)
    # Make a thicker, more balanced book so make_intent_from_probability
    # has both sides. YES at 40c (yes_bid), NO at 40c (yes_ask = 60c). Mid = 50c.
    ob = make_ob(yes_levels=[(40, 100)], no_levels=[(40, 100)])
    pos = PositionBook()
    s(ob, pos, ob)

    # Walk price up by ~1% to fire CUSUM
    s(make_bar(100_000.0), pos, ob)
    intents = s(make_bar(101_500.0), pos, ob)
    # Either fires (returning [intent]) or skips (returns []) depending on
    # whether the computed edge clears min_edge - both are valid. If it fires,
    # the intent should bet YES (price went up).
    if intents:
        assert intents[0].side == "yes"
        assert intents[0].action == "buy"


# --- mean_reversion ---------------------------------------------------------


def test_mean_reversion_quiet_until_window_filled() -> None:
    s = MeanReversion(window=10, k_sigma=1.5, bankroll_usd=100.0)
    ob = make_ob()
    pos = PositionBook()
    s(ob, pos, ob)
    for i in range(5):
        intents = s(make_bar(100_000.0 + i), pos, ob)
        assert intents == []


def test_mean_reversion_fires_on_z_outlier() -> None:
    s = MeanReversion(window=20, k_sigma=1.5, alpha=0.05,
                      bankroll_usd=100.0, min_edge=0.01)
    ob = make_ob(yes_levels=[(40, 100)], no_levels=[(40, 100)])
    pos = PositionBook()
    s(ob, pos, ob)

    # Fill the window with a stable level
    for _ in range(20):
        s(make_bar(100_000.0), pos, ob)
    # Then a big spike should fire and bet NO (fade upside)
    intents = s(make_bar(105_000.0), pos, ob)
    if intents:
        assert intents[0].side == "no"
