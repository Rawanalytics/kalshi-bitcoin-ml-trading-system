"""PaperExecutor - Executor implementation backed by KalshiFillModel.

Thin adapter around KalshiFillModel: same code paths, same data shapes, same
fills. With it the engine does not have to know whether it is paper or live.

The simulation logic (resting maker orders, walking the book as a taker, the
fee formula) is in src/paper_trade/fill_model.py.
"""

from __future__ import annotations

import pandas as pd

from src.execution.base import ExecutionResult
from src.paper_trade.events import (
    Fill,
    KalshiOrderbookUpdate,
    KalshiTrade,
    OrderIntent,
)
from src.paper_trade.fill_model import KalshiFillModel


class PaperExecutor:
    """Wraps KalshiFillModel. Implements Executor Protocol (structural typing,
    no inheritance - the Protocol is in src.execution.base)."""

    def __init__(self, fill_model: KalshiFillModel) -> None:
        self._fill_model = fill_model

    async def execute(
        self,
        intent: OrderIntent,
        latest_ob: KalshiOrderbookUpdate | None,
        ts: pd.Timestamp,
    ) -> ExecutionResult:
        # Sync call wrapped in an async method - KalshiFillModel.fill() doesn't
        # do I/O, so no await needed. Async signature exists to match
        # LiveExecutor, which does await REST.
        result = self._fill_model.fill(intent, latest_ob, ts)
        return ExecutionResult(
            fills=list(result.fills),
            unfilled_contracts=result.unfilled_contracts,
            rejection_reason=result.rejection_reason,
        )

    def on_kalshi_trade(
        self,
        trade: KalshiTrade,
        ts: pd.Timestamp,
    ) -> list[Fill]:
        return self._fill_model.on_kalshi_trade(trade, ts)

    def on_orderbook_update(
        self,
        ob: KalshiOrderbookUpdate,
        ts: pd.Timestamp,
    ) -> None:
        self._fill_model.on_orderbook_update(ob, ts)
