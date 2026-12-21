"""Paper-trading harness.

Submodules:
    events      -- typed events flowing through the engine.
    positions   -- per-market position book + PnL tracker.
    fill_model  -- simulates Kalshi fills given orderbook + intent.
    trade_log   -- sqlite writer for every fill.
    engine      -- orchestrates Kalshi WS + Coinbase WS + strategy + fills.
"""

from src.paper_trade.events import (
    BTCBarClosed,
    BTCTick,
    Fill,
    KalshiMarketSnapshot,
    KalshiOrderbookUpdate,
    OrderIntent,
    PositionSnapshot,
)
from src.paper_trade.fill_model import FillModelResult, KalshiFillModel, kalshi_fee_cents
from src.paper_trade.positions import PositionBook
from src.paper_trade.trade_log import TradeLog

__all__ = [
    "BTCBarClosed", "BTCTick", "Fill", "FillModelResult",
    "KalshiFillModel", "KalshiMarketSnapshot", "KalshiOrderbookUpdate",
    "OrderIntent", "PositionBook", "PositionSnapshot",
    "TradeLog", "kalshi_fee_cents",
]
