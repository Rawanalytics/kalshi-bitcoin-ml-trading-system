"""Quick smoke test for the historical trade payload parser.

We don't hit the real Coinbase API in unit tests - that would be slow and
flaky. Just verify our parser handles the documented payload format.
"""

from __future__ import annotations

import pandas as pd

from src.data.coinbase_backfill import _trade_from_payload


SAMPLE_PAYLOAD_SELL_MAKER = {
    "time": "2026-04-30T20:00:00.123456Z",
    "trade_id": 12345,
    "price": "76400.50",
    "size": "0.0123",
    "side": "sell",   # MAKER was sell -> taker bought -> we map to side=+1
}

SAMPLE_PAYLOAD_BUY_MAKER = {
    "time": "2026-04-30T20:00:01.123456Z",
    "trade_id": 12346,
    "price": "76401.00",
    "size": "0.0050",
    "side": "buy",    # MAKER was buy -> taker sold -> side=-1
}


def test_parses_sell_maker_as_buy_aggressor() -> None:
    t = _trade_from_payload(SAMPLE_PAYLOAD_SELL_MAKER, "BTC-USD")
    assert t.trade_id == 12345
    assert t.product_id == "BTC-USD"
    assert t.price == 76400.50
    assert t.size == 0.0123
    assert t.side == 1     # taker was buyer
    assert t.ts.tzinfo is not None


def test_parses_buy_maker_as_sell_aggressor() -> None:
    t = _trade_from_payload(SAMPLE_PAYLOAD_BUY_MAKER, "BTC-USD")
    assert t.side == -1    # taker was seller


def test_unknown_side_returns_zero() -> None:
    t = _trade_from_payload({**SAMPLE_PAYLOAD_BUY_MAKER, "side": "neutral"}, "BTC-USD")
    assert t.side == 0
