"""Executor Protocol - the chokepoint between strategy intents and order routing.

The engine emits OrderIntents via the strategy callback and pushes each one
to an Executor.execute(). Three methods total:

    execute(intent, latest_ob, ts) -> ExecutionResult
        Process a single OrderIntent. PaperExecutor delegates to KalshiFillModel
        (simulated fills); LiveExecutor calls Kalshi REST + polls for fills.
        Async because LiveExecutor needs to await REST + fill polling. Paper
        just returns synchronously without awaiting anything.

    on_kalshi_trade(trade, ts) -> list[Fill]
        Optional hook. Paper uses this to drive resting-order fill simulation
        (maker fills). Live returns an empty list - real fills come from Kalshi,
        not from local trade observation.

    on_orderbook_update(ob, ts) -> None
        Optional hook. Paper uses this to expire stale resting orders. Live no-op.

ExecutionResult mirrors the pre-existing FillModelResult shape so callers don't
need to special-case paper vs live.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd

from src.paper_trade.events import (
    Fill,
    KalshiOrderbookUpdate,
    KalshiTrade,
    OrderIntent,
)


@dataclass(frozen=True)
class ExecutionResult:
    """The outcome of executing a single OrderIntent.

    fills:              zero-or-more Fill objects to apply to PositionBook + trade log
    unfilled_contracts: contracts requested but not filled (rejected or queued)
    rejection_reason:   human-readable reason if fills is empty AND we rejected,
                        otherwise None (the order was accepted, just may not have
                        filled fully - e.g. resting limit waiting for crossing).
    """

    fills: list[Fill]
    unfilled_contracts: int
    rejection_reason: str | None = None


class Executor(Protocol):
    """Strategy-side routing target. Paper or live, the engine doesn't care."""

    async def execute(
        self,
        intent: OrderIntent,
        latest_ob: KalshiOrderbookUpdate | None,
        ts: pd.Timestamp,
    ) -> ExecutionResult:
        """Process one OrderIntent. Must not raise on expected failures -
        return ExecutionResult with rejection_reason instead."""
        ...

    def on_kalshi_trade(
        self,
        trade: KalshiTrade,
        ts: pd.Timestamp,
    ) -> list[Fill]:
        """Called when the engine observes a Kalshi trade. Paper uses this to
        fill resting limit orders. Live returns []."""
        ...

    def on_orderbook_update(
        self,
        ob: KalshiOrderbookUpdate,
        ts: pd.Timestamp,
    ) -> None:
        """Called on each orderbook update. Paper uses this to expire stale
        resting orders. Live no-op."""
        ...
