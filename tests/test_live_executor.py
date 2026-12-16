"""Unit tests for LiveExecutor.

Self-contained, no pytest dependency - run with `python3 tests/test_live_executor.py`
from the project root. Each test mocks KalshiREST with a hand-rolled fake so
we exercise the full execute() control flow without touching the network.

Coverage:
    * happy path market order - full fill
    * happy path limit order - full fill at limit price
    * partial fill across two polls
    * IOC no-fill (order placed, no fills returned)
    * 4xx rejection from create_order
    * exception during create_order (e.g. network)
    * dedup: same fill returned twice -> counted once
    * intent validation: zero contracts, ticker mismatch, limit without price
    * make_client_order_id determinism + uniqueness
    * on_kalshi_trade and on_orderbook_update are no-ops

The assumptions in live.py about fees, the maker flag and the dedup key are
checked against Kalshi's demo API by scripts/l3_live_executor_demo.py. These
unit tests use hand-written fakes of the responses.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.execution.live import LiveExecutor, make_client_order_id
from src.kalshi_client.errors import KalshiAPIError  # zero-dep, no httpx
from src.paper_trade.events import (
    KalshiOrderbookUpdate,
    KalshiTrade,
    OrderIntent,
)


# --- Fake KalshiREST ---------------------------------------------------------


class FakeKalshiREST:
    """Records calls + returns scripted responses.

    `fills_sequence` is an iterator of /portfolio/fills responses returned on
    successive polls - letting tests simulate fills appearing over time."""

    def __init__(
        self,
        *,
        create_order_response: dict[str, Any] | Exception | None = None,
        fills_sequence: Iterator[dict[str, Any] | Exception] | None = None,
        cancel_order_response: dict[str, Any] | Exception | None = None,
    ) -> None:
        # Default create_order response mirrors the real Kalshi shape verified
        # in the demo run on 2026-06-11: order_id, status, fill_count_fp, remaining_count_fp.
        # Status="open" + remaining > 0 means the executor SHOULD attempt a
        # cancel if fills don't materialize (it's a resting limit order).
        # Tests can override with a custom dict to simulate immediate execution.
        self._create_order_response = create_order_response or {
            "order": {
                "order_id": "test_order_1",
                "status": "open",
                "fill_count_fp": "0",
                "remaining_count_fp": "10",
            }
        }
        self._fills_sequence = fills_sequence or iter([{"fills": []}])
        self._cancel_order_response = cancel_order_response or {"order": {"status": "canceled"}}
        self.create_order_calls: list[dict[str, Any]] = []
        self.get_fills_calls: list[dict[str, Any]] = []
        self.cancel_order_calls: list[str] = []

    async def create_order(self, **kwargs: Any) -> dict[str, Any]:
        self.create_order_calls.append(kwargs)
        if isinstance(self._create_order_response, Exception):
            raise self._create_order_response
        return self._create_order_response

    async def get_fills(self, *, ticker: str | None = None, limit: int = 100) -> dict[str, Any]:
        self.get_fills_calls.append({"ticker": ticker, "limit": limit})
        try:
            resp = next(self._fills_sequence)
        except StopIteration:
            return {"fills": []}
        if isinstance(resp, Exception):
            raise resp
        return resp

    async def cancel_order(self, order_id: str) -> dict[str, Any]:
        self.cancel_order_calls.append(order_id)
        if isinstance(self._cancel_order_response, Exception):
            raise self._cancel_order_response
        return self._cancel_order_response

    # --- positions endpoint ------------------------------------------

    def set_positions_response(
        self, resp: dict[str, Any] | Exception,
    ) -> None:
        """Set the response that the next call to get_positions() returns."""
        self._positions_response = resp

    async def get_positions(
        self, *, ticker: str | None = None,
    ) -> dict[str, Any]:
        resp = getattr(self, "_positions_response", {"market_positions": []})
        if isinstance(resp, Exception):
            raise resp
        return resp


# --- Test harness ------------------------------------------------------------


_PASSED = 0
_FAILED = 0
_FAILURES: list[str] = []


def _test(name: str, coro: Any) -> None:
    """Run an async test, track pass/fail."""
    global _PASSED, _FAILED
    try:
        asyncio.run(coro)
        _PASSED += 1
        print(f"PASS  {name}")
    except AssertionError as e:
        _FAILED += 1
        _FAILURES.append(f"{name}: {e}")
        print(f"FAIL  {name}: {e}")
    except Exception as e:
        _FAILED += 1
        _FAILURES.append(f"{name}: unexpected {type(e).__name__}: {e}")
        print(f"FAIL  {name}: unexpected {type(e).__name__}: {e}")


def _test_sync(name: str, fn: Any) -> None:
    """Run a sync test, track pass/fail."""
    global _PASSED, _FAILED
    try:
        fn()
        _PASSED += 1
        print(f"PASS  {name}")
    except AssertionError as e:
        _FAILED += 1
        _FAILURES.append(f"{name}: {e}")
        print(f"FAIL  {name}: {e}")


# --- Fixtures ----------------------------------------------------------------


MKT = "KXBTC15M-26JUN111630-30"
TS = pd.Timestamp("2026-06-11T20:00:00", tz="UTC")
OB = KalshiOrderbookUpdate(
    ts=TS, market_ticker=MKT,
    yes_levels=[(52, 100), (45, 100)],
    no_levels=[(55, 100), (48, 100)],
)


def _intent(**overrides: Any) -> OrderIntent:
    defaults: dict[str, Any] = dict(
        market_ticker=MKT, side="yes", action="buy", type_="market",
        contracts=10, reason="test",
    )
    defaults.update(overrides)
    return OrderIntent(**defaults)


def _fake_fill(
    *,
    order_id: str = "test_order_1",
    count: int = 10,
    yes_price: int = 52,
    side: str = "yes",
    fee_dollars: float = 0.004,
    is_taker: bool = True,
    trade_id: str | None = "trade_1",
    coid: str | None = None,  # ignored (real Kalshi fills don't include it)
) -> dict[str, Any]:
    """Construct a fill dict matching the real Kalshi /portfolio/fills shape
    verified in the demo run on 2026-06-11. Key naming: count_fp + yes_price_dollars +
    no_price_dollars + fee_cost (all STRING-encoded), is_taker (bool),
    trade_id + fill_id + order_id (UUIDs)."""
    no_cents = 100 - yes_price
    return {
        "trade_id": trade_id,
        "fill_id": trade_id,
        "order_id": order_id,
        "ticker": MKT,
        "market_ticker": MKT,
        "side": side,
        "action": "buy",
        "count_fp": f"{count}.00",
        "yes_price_dollars": f"{yes_price / 100:.4f}",
        "no_price_dollars": f"{no_cents / 100:.4f}",
        "fee_cost": f"{fee_dollars:.6f}",
        "is_taker": is_taker,
        "created_time": "2026-06-11T20:00:01.234Z",
        "ts": 1781210287,
    }


# --- Tests -------------------------------------------------------------------


async def t_happy_market_full_fill() -> None:
    intent = _intent(side="yes", action="buy", type_="market", contracts=10)
    coid = make_client_order_id(intent, TS)
    rest = FakeKalshiREST(
        fills_sequence=iter([{"fills": [_fake_fill(coid=coid, count=10)]}])
    )
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=1.0, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)

    assert len(result.fills) == 1, f"expected 1 fill, got {len(result.fills)}"
    f = result.fills[0]
    assert f.contracts == 10, f"contracts {f.contracts}"
    assert f.price_cents == 52, f"price_cents {f.price_cents}"
    assert f.side == "yes"
    assert f.action == "buy"
    assert f.is_maker is False, "is_maker should be False (is_taker=True)"
    assert abs(f.fee_cents - 0.4) < 1e-9, f"fee_cents {f.fee_cents} (expected 0.4 = 0.004*100)"
    assert result.unfilled_contracts == 0
    assert result.rejection_reason is None

    # create_order was called with the right shape
    assert len(rest.create_order_calls) == 1
    call = rest.create_order_calls[0]
    assert call["ticker"] == MKT
    assert call["side"] == "yes"
    assert call["action"] == "buy"
    assert call["type_"] == "market"
    assert call["count"] == 10
    # time_in_force omitted - Kalshi rejects "IOC"/"GTC"/"FOK" string enums
    assert "time_in_force" not in call
    assert call["client_order_id"] == coid
    # Market YES BUY translates to aggressive limit at 99c (Kalshi requires a
    # price on all orders incl. market). Verified in the demo run on 2026-06-11.
    assert call["yes_price"] == 99
    assert call["no_price"] is None


async def t_happy_limit_yes_bid_full_fill() -> None:
    intent = _intent(type_="limit", limit_price_cents=45, side="yes", action="buy")
    coid = make_client_order_id(intent, TS)
    rest = FakeKalshiREST(
        fills_sequence=iter([{"fills": [_fake_fill(coid=coid, count=10, yes_price=45)]}])
    )
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=1.0, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)

    assert len(result.fills) == 1
    assert result.fills[0].price_cents == 45
    assert result.unfilled_contracts == 0

    call = rest.create_order_calls[0]
    assert call["type_"] == "limit"
    assert call["yes_price"] == 45
    assert call["no_price"] is None


async def t_happy_limit_no_bid_full_fill() -> None:
    intent = _intent(type_="limit", limit_price_cents=48, side="no", action="buy", contracts=5)
    coid = make_client_order_id(intent, TS)
    rest = FakeKalshiREST(
        fills_sequence=iter([{"fills": [_fake_fill(coid=coid, count=5, side="no", yes_price=52)]}])
    )
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=1.0, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)

    assert len(result.fills) == 1
    assert result.fills[0].side == "no"
    assert result.fills[0].price_cents == 48, f"NO-side price should come from no_price (100-yes=48), got {result.fills[0].price_cents}"

    call = rest.create_order_calls[0]
    assert call["no_price"] == 48
    assert call["yes_price"] is None


async def t_partial_fill_across_two_polls() -> None:
    intent = _intent(contracts=10)
    coid = make_client_order_id(intent, TS)
    rest = FakeKalshiREST(
        fills_sequence=iter([
            {"fills": [_fake_fill(coid=coid, count=6, trade_id="t1")]},  # first poll: 6 filled
            {"fills": [
                _fake_fill(coid=coid, count=6, trade_id="t1"),  # already seen, dedupe
                _fake_fill(coid=coid, count=4, trade_id="t2"),  # new
            ]},
        ])
    )
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=2.0, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)

    assert len(result.fills) == 2, f"expected 2 fills (dedupe applied), got {len(result.fills)}"
    total_contracts = sum(f.contracts for f in result.fills)
    assert total_contracts == 10, f"expected total 10 contracts, got {total_contracts}"
    assert result.unfilled_contracts == 0


async def t_dedup_same_trade_id_returned_twice() -> None:
    intent = _intent(contracts=10)
    coid = make_client_order_id(intent, TS)
    rest = FakeKalshiREST(
        fills_sequence=iter([
            {"fills": [_fake_fill(coid=coid, count=6, trade_id="t1")]},
            {"fills": [_fake_fill(coid=coid, count=6, trade_id="t1")]},   # same row, would double-count without dedup
            {"fills": [_fake_fill(coid=coid, count=6, trade_id="t1")]},
        ])
    )
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=2.0, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)

    total = sum(f.contracts for f in result.fills)
    assert total == 6, f"dedup failed: total contracts {total} (expected 6)"
    assert result.unfilled_contracts == 4  # 10 - 6 partial


async def t_market_no_fill() -> None:
    """Market order placed, no fills returned within the poll window.
    Market orders are NOT cancelled by LiveExecutor (they don't rest)."""
    intent = _intent(contracts=10)  # default market YES BUY
    rest = FakeKalshiREST(
        fills_sequence=iter([{"fills": []}, {"fills": []}, {"fills": []}])
    )
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=0.5, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)

    assert result.fills == []
    assert result.unfilled_contracts == 10
    assert result.rejection_reason == "no_fill_in_window"
    # Market orders never rest, so no cancel attempt
    assert rest.cancel_order_calls == []


async def t_limit_partial_fill_cancels_remainder() -> None:
    """Limit order that only partially fills should have its unfilled
    remainder cancelled (since we can't use IOC TIF - Kalshi rejects it)."""
    intent = _intent(type_="limit", limit_price_cents=45, contracts=10)
    rest = FakeKalshiREST(
        create_order_response={"order": {
            "order_id": "test_order_42",
            "status": "open",
            "fill_count_fp": "0",
            "remaining_count_fp": "10",
        }},
        fills_sequence=iter([
            {"fills": [_fake_fill(order_id="test_order_42", count=4, yes_price=45, trade_id="t1")]},
            {"fills": [_fake_fill(order_id="test_order_42", count=4, yes_price=45, trade_id="t1")]},
        ]),
    )
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=0.5, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)

    assert sum(f.contracts for f in result.fills) == 4
    assert result.unfilled_contracts == 6
    # Cancel should have been invoked with the order_id from create_order response
    assert rest.cancel_order_calls == ["test_order_42"]


async def t_limit_full_fill_does_not_cancel() -> None:
    """Fully-filled limit orders should NOT trigger cancel."""
    intent = _intent(type_="limit", limit_price_cents=45, contracts=10)
    coid = make_client_order_id(intent, TS)
    rest = FakeKalshiREST(
        fills_sequence=iter([{"fills": [_fake_fill(coid=coid, count=10, yes_price=45)]}]),
    )
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=0.5, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)

    assert sum(f.contracts for f in result.fills) == 10
    assert result.unfilled_contracts == 0
    assert rest.cancel_order_calls == []  # full fill, no cancel needed


async def t_cancel_failure_is_swallowed() -> None:
    """If cancel itself errors, executor should log and continue -
    not crash. Reconciliation catches the resulting orphan order."""
    intent = _intent(type_="limit", limit_price_cents=45, contracts=10)
    coid = make_client_order_id(intent, TS)
    rest = FakeKalshiREST(
        create_order_response={"order": {"order_id": "ord_x", "status": "open"}},
        fills_sequence=iter([{"fills": []}, {"fills": []}]),
        cancel_order_response=ConnectionError("kalshi cancel down"),
    )
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=0.3, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)
    # Result should still be assembled cleanly despite cancel failure
    assert result.fills == []
    assert result.unfilled_contracts == 10
    assert rest.cancel_order_calls == ["ord_x"]  # was attempted


async def t_kalshi_4xx_rejection() -> None:
    intent = _intent()
    err = KalshiAPIError(403, '{"error":"insufficient_balance"}')
    rest = FakeKalshiREST(create_order_response=err)
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=0.5, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)

    assert result.fills == []
    assert result.unfilled_contracts == 10
    assert result.rejection_reason is not None
    assert "kalshi_api_403" in result.rejection_reason
    assert "insufficient_balance" in result.rejection_reason

    # Crucially: no fill polls should happen if create_order rejected
    assert rest.get_fills_calls == []


async def t_network_exception_during_create_order() -> None:
    intent = _intent()
    rest = FakeKalshiREST(create_order_response=ConnectionError("kalshi down"))
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=0.5, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)

    assert result.fills == []
    assert result.unfilled_contracts == 10
    assert result.rejection_reason is not None
    assert "ConnectionError" in result.rejection_reason
    assert "kalshi down" in result.rejection_reason


async def t_invalid_intent_zero_contracts() -> None:
    intent = _intent(contracts=0)
    rest = FakeKalshiREST()
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=0.5, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)
    assert result.fills == []
    assert result.rejection_reason == "non-positive contracts"
    assert rest.create_order_calls == []  # never placed


async def t_invalid_intent_ticker_mismatch() -> None:
    intent = _intent(market_ticker="KXBTC15M-OTHER")
    rest = FakeKalshiREST()
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=0.5, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)
    assert result.fills == []
    assert "intent_ticker_mismatch" in (result.rejection_reason or "")
    assert rest.create_order_calls == []


async def t_invalid_intent_limit_without_price() -> None:
    intent = _intent(type_="limit", limit_price_cents=None)
    rest = FakeKalshiREST()
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=0.5, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)
    assert result.fills == []
    assert result.rejection_reason == "limit_order_missing_price"
    assert rest.create_order_calls == []


async def t_maker_fill_is_maker_true() -> None:
    """is_taker=False -> is_maker=True propagates correctly."""
    intent = _intent(type_="limit", limit_price_cents=45)
    coid = make_client_order_id(intent, TS)
    rest = FakeKalshiREST(
        fills_sequence=iter([{"fills": [_fake_fill(
            coid=coid, count=10, yes_price=45, is_taker=False,
        )]}])
    )
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=1.0, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)
    assert result.fills[0].is_maker is True


async def t_poll_exception_then_recovery() -> None:
    """If a single poll raises, executor should keep polling until timeout."""
    intent = _intent(contracts=10)
    coid = make_client_order_id(intent, TS)
    rest = FakeKalshiREST(
        fills_sequence=iter([
            ConnectionError("transient"),
            {"fills": [_fake_fill(coid=coid, count=10)]},
        ])
    )
    ex = LiveExecutor(rest, MKT, fill_poll_timeout_s=2.0, fill_poll_interval_s=0.05)
    result = await ex.execute(intent, OB, TS)
    assert sum(f.contracts for f in result.fills) == 10


def t_client_order_id_determinism() -> None:
    """Same intent + ts -> same coid. Idempotency guarantee."""
    intent = _intent()
    coid1 = make_client_order_id(intent, TS)
    coid2 = make_client_order_id(intent, TS)
    assert coid1 == coid2, f"{coid1} != {coid2}"

    # Different intent -> different coid
    intent_b = _intent(contracts=5)
    coid3 = make_client_order_id(intent_b, TS)
    assert coid1 != coid3

    # Different ts -> different coid
    ts2 = TS + pd.Timedelta(milliseconds=1)
    coid4 = make_client_order_id(intent, ts2)
    assert coid1 != coid4

    # Format check - short fixed-length form to stay under Kalshi's coid limit
    assert coid1.startswith("v12-")
    # 24 chars total: "v12-" + 20-char sha256 prefix
    assert len(coid1) == 24, f"expected 24 chars, got {len(coid1)}: {coid1!r}"


# --- reconciliation tests -----------------------------------------------


class _FakePositionBook:
    """Minimal PositionBook stand-in for reconciliation tests."""

    def __init__(self, net_by_ticker: dict[str, int]) -> None:
        self._net = dict(net_by_ticker)

    def net_yes_contracts(self, ticker: str) -> int:
        return self._net.get(ticker, 0)


async def t_reconcile_ok_when_positions_agree() -> None:
    """Kalshi reports net +3 YES, internal book has +3 YES -> OK."""
    rest = FakeKalshiREST()
    rest.set_positions_response({"market_positions": [
        {"ticker": MKT, "position_fp": "3.00", "resting_orders_count": 0},
    ]})
    ex = LiveExecutor(rest, MKT)
    book = _FakePositionBook({MKT: 3})
    result = await ex.reconcile_once(book)
    assert result == "OK", f"expected OK, got {result!r}"


async def t_reconcile_ok_when_both_flat() -> None:
    """Empty Kalshi response + flat internal book -> OK."""
    rest = FakeKalshiREST()
    rest.set_positions_response({"market_positions": []})
    ex = LiveExecutor(rest, MKT)
    book = _FakePositionBook({})
    result = await ex.reconcile_once(book)
    assert result == "OK"


async def t_reconcile_diverge_short_internal() -> None:
    """Kalshi shows +3, internal shows 0 -> DIVERGE (missed a fill)."""
    rest = FakeKalshiREST()
    rest.set_positions_response({"market_positions": [
        {"ticker": MKT, "position_fp": "3.00", "resting_orders_count": 0},
    ]})
    ex = LiveExecutor(rest, MKT)
    book = _FakePositionBook({MKT: 0})
    result = await ex.reconcile_once(book)
    assert result == "DIVERGE"


async def t_reconcile_diverge_no_position() -> None:
    """Kalshi shows -2 (NO position), internal shows 0 -> DIVERGE."""
    rest = FakeKalshiREST()
    rest.set_positions_response({"market_positions": [
        {"ticker": MKT, "position_fp": "-2.00", "resting_orders_count": 0},
    ]})
    ex = LiveExecutor(rest, MKT)
    book = _FakePositionBook({MKT: 0})
    result = await ex.reconcile_once(book)
    assert result == "DIVERGE"


async def t_reconcile_signed_match_no_position() -> None:
    """Kalshi shows -2 (NO position) and internal has yes-no=-2 -> OK."""
    rest = FakeKalshiREST()
    rest.set_positions_response({"market_positions": [
        {"ticker": MKT, "position_fp": "-2.00", "resting_orders_count": 0},
    ]})
    ex = LiveExecutor(rest, MKT)
    book = _FakePositionBook({MKT: -2})
    result = await ex.reconcile_once(book)
    assert result == "OK"


async def t_reconcile_resting_orders_logged_even_when_agreeing() -> None:
    """Net agrees but resting > 0 -> still OK (warns separately, doesn't DIVERGE)."""
    rest = FakeKalshiREST()
    rest.set_positions_response({"market_positions": [
        {"ticker": MKT, "position_fp": "1.00", "resting_orders_count": 2},
    ]})
    ex = LiveExecutor(rest, MKT)
    book = _FakePositionBook({MKT: 1})
    result = await ex.reconcile_once(book)
    assert result == "OK"  # net matches; resting is logged as a warning but not a diverge


async def t_reconcile_error_on_kalshi_failure() -> None:
    """Kalshi REST raises -> ERROR (not DIVERGE - transient shouldn't HALT)."""
    rest = FakeKalshiREST()
    rest.set_positions_response(ConnectionError("kalshi positions down"))
    ex = LiveExecutor(rest, MKT)
    book = _FakePositionBook({})
    result = await ex.reconcile_once(book)
    assert result == "ERROR"


async def t_reconcile_ignores_other_tickers() -> None:
    """Response includes other tickers; only count the one we care about."""
    rest = FakeKalshiREST()
    rest.set_positions_response({"market_positions": [
        {"ticker": "OTHER-MARKET", "position_fp": "100.00", "resting_orders_count": 0},
        {"ticker": MKT, "position_fp": "1.00", "resting_orders_count": 0},
    ]})
    ex = LiveExecutor(rest, MKT)
    book = _FakePositionBook({MKT: 1})
    result = await ex.reconcile_once(book)
    assert result == "OK"


def t_hooks_are_noop() -> None:
    """on_kalshi_trade returns []; on_orderbook_update returns None."""
    rest = FakeKalshiREST()
    ex = LiveExecutor(rest, MKT)
    trade = KalshiTrade(
        ts=TS, market_ticker=MKT, yes_price=50, count=5, signed_count=5, taker_side="yes",
    )
    assert ex.on_kalshi_trade(trade, TS) == []
    assert ex.on_orderbook_update(OB, TS) is None


# --- Main --------------------------------------------------------------------


if __name__ == "__main__":
    _test("happy market full fill", t_happy_market_full_fill())
    _test("happy limit YES bid full fill", t_happy_limit_yes_bid_full_fill())
    _test("happy limit NO bid full fill", t_happy_limit_no_bid_full_fill())
    _test("partial fill across two polls", t_partial_fill_across_two_polls())
    _test("dedup: same trade_id returned twice", t_dedup_same_trade_id_returned_twice())
    _test("market order no fill in window", t_market_no_fill())
    _test("limit partial fill cancels remainder", t_limit_partial_fill_cancels_remainder())
    _test("limit full fill does NOT cancel", t_limit_full_fill_does_not_cancel())
    _test("cancel failure is swallowed (best-effort)", t_cancel_failure_is_swallowed())
    _test("kalshi 4xx rejection", t_kalshi_4xx_rejection())
    _test("network exception during create_order", t_network_exception_during_create_order())
    _test("invalid intent: zero contracts", t_invalid_intent_zero_contracts())
    _test("invalid intent: ticker mismatch", t_invalid_intent_ticker_mismatch())
    _test("invalid intent: limit without price", t_invalid_intent_limit_without_price())
    _test("maker fill (is_taker=False -> is_maker=True)", t_maker_fill_is_maker_true())
    _test("poll exception then recovery", t_poll_exception_then_recovery())
    _test("reconcile: OK when positions agree (long YES)", t_reconcile_ok_when_positions_agree())
    _test("reconcile: OK when both flat", t_reconcile_ok_when_both_flat())
    _test("reconcile: DIVERGE when kalshi has position internal doesn't", t_reconcile_diverge_short_internal())
    _test("reconcile: DIVERGE on NO-side mismatch", t_reconcile_diverge_no_position())
    _test("reconcile: OK on signed match (NO position)", t_reconcile_signed_match_no_position())
    _test("reconcile: resting_orders_count > 0 doesn't trigger DIVERGE", t_reconcile_resting_orders_logged_even_when_agreeing())
    _test("reconcile: ERROR on kalshi REST failure (not DIVERGE)", t_reconcile_error_on_kalshi_failure())
    _test("reconcile: ignores positions on other tickers", t_reconcile_ignores_other_tickers())
    _test_sync("client_order_id determinism", t_client_order_id_determinism)
    _test_sync("on_kalshi_trade / on_orderbook_update are no-ops", t_hooks_are_noop)

    print()
    print("=" * 60)
    print(f"RESULT: {_PASSED} passed, {_FAILED} failed")
    if _FAILURES:
        print()
        print("FAILURES:")
        for f in _FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    print("=" * 60)
