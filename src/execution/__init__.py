"""Execution layer - pluggable order routing.

The engine processes events and emits OrderIntents via the strategy callback.
What happens to an OrderIntent - simulated fill vs real Kalshi REST call - is
controlled by an `Executor` implementation injected into the engine.

Two implementations:
    PaperExecutor (src.execution.paper):
        Wraps the KalshiFillModel. Used for paper trading.
    LiveExecutor (src.execution.live):
        Wraps KalshiREST.create_order() + fill polling. Used when
        EXECUTION_MODE=live and the kill-switch gates are satisfied.

The selection happens in PaperTradeEngine.__init__ based on the
EXECUTION_MODE env var (default `paper`). Live mode is behind a three-gate
kill switch, described in PaperTradeEngine.
"""

from src.execution.base import Executor, ExecutionResult
from src.execution.live import LiveExecutor, make_client_order_id
from src.execution.paper import PaperExecutor

__all__ = [
    "Executor",
    "ExecutionResult",
    "LiveExecutor",
    "PaperExecutor",
    "make_client_order_id",
]
