"""Coinbase Advanced Trade WebSocket consumer for BTC-USD spot trades.

Subscribes to the public 'market_trades' channel, which streams every executed
trade on Coinbase's BTC-USD book in near-real-time. No authentication is
required for public market data.

Why Coinbase: it's one of the constituent exchanges that produces the CME CF
Bitcoin Real-Time Index (BRTI) - Kalshi's settlement source. Coinbase has
the deepest US-regulated BTC liquidity, so its price is highly correlated
with BRTI (>0.999 at minute resolution). Free public WebSocket. Reliable.

Endpoint: wss://advanced-trade-ws.coinbase.com
Subscribe payload:
    {"type": "subscribe", "product_ids": ["BTC-USD"], "channel": "market_trades"}

Inbound message shape (events-based):
    {
      "channel": "market_trades",
      "client_id": "",
      "timestamp": "...",
      "sequence_num": 0,
      "events": [
        {
          "type": "snapshot" | "update",
          "trades": [
            {"trade_id": "12345", "product_id": "BTC-USD",
             "price": "30000.00", "size": "0.001",
             "side": "BUY" | "SELL", "time": "..."}
          ]
        }
      ]
    }

Side semantics: 'BUY' means the taker (aggressor) was the buyer
(price ticked up). We map BUY -> +1 and SELL -> -1 so it plugs straight into
the dollar imbalance bar code.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass

import pandas as pd
import websockets

log = logging.getLogger(__name__)

COINBASE_ADVANCED_WS = "wss://advanced-trade-ws.coinbase.com"


@dataclass(frozen=True)
class CoinbaseTrade:
    """Normalized trade tick. Side is +1 (buy aggressor) or -1 (sell aggressor)."""

    ts: pd.Timestamp
    trade_id: int
    product_id: str
    price: float
    size: float       # base units (BTC)
    side: int         # +1 buyer-initiated, -1 seller-initiated

    def to_dict(self) -> dict:
        return {
            "ts": self.ts,
            "trade_id": self.trade_id,
            "product_id": self.product_id,
            "price": self.price,
            "size": self.size,
            "side": self.side,
        }


class CoinbaseWS:
    """Async public WebSocket client for Coinbase Advanced Trade market_trades."""

    def __init__(
        self,
        products: list[str] | None = None,
        url: str = COINBASE_ADVANCED_WS,
    ):
        self._url = url
        self._products = products or ["BTC-USD"]
        self._ws = None  # type: ignore[assignment]

    async def __aenter__(self) -> "CoinbaseWS":
        await self.connect()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    async def connect(self) -> None:
        self._ws = await websockets.connect(
            self._url, ping_interval=20, ping_timeout=10
        )
        await self._ws.send(
            json.dumps(
                {
                    "type": "subscribe",
                    "product_ids": self._products,
                    "channel": "market_trades",
                }
            )
        )
        log.info(
            "Coinbase WS connected, subscribed to market_trades for %s",
            self._products,
        )

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    async def stream_trades(self) -> AsyncIterator[CoinbaseTrade]:
        """Yield parsed CoinbaseTrade objects until the WS closes."""
        if self._ws is None:
            raise RuntimeError("WebSocket not connected")
        async for raw in self._ws:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                log.warning("Bad Coinbase WS frame (not JSON): %r", str(raw)[:200])
                continue
            if msg.get("channel") != "market_trades":
                continue
            for event in msg.get("events", []):
                # Coinbase delivers trades within an event in REVERSE chronological
                # order (newest first). The snapshot event at subscription contains
                # the last ~50 trades - without reversing here, the rest of the
                # pipeline sees backwards-time data and breaks. Update events also
                # batch trades newest-first when multiple fills happen within the
                # same matching engine cycle. Always reverse to get oldest-first.
                trades = event.get("trades", [])
                for t in reversed(trades):
                    try:
                        yield self._parse_trade(t)
                    except (KeyError, ValueError) as e:
                        log.warning("Bad trade payload (%s): %r", e, t)

    @staticmethod
    def _parse_trade(t: dict) -> CoinbaseTrade:
        side_str = str(t["side"]).upper()
        side = 1 if side_str == "BUY" else -1
        return CoinbaseTrade(
            ts=pd.Timestamp(t["time"]),
            trade_id=int(t["trade_id"]),
            product_id=str(t["product_id"]),
            price=float(t["price"]),
            size=float(t["size"]),
            side=side,
        )

    async def stream_with_reconnect(
        self,
        *,
        backoff_initial: float = 1.0,
        backoff_max: float = 60.0,
    ) -> AsyncIterator[CoinbaseTrade]:
        """Yield trades forever, reconnecting on disconnect with exp backoff."""
        backoff = backoff_initial
        while True:
            try:
                if self._ws is None:
                    await self.connect()
                async for trade in self.stream_trades():
                    backoff = backoff_initial
                    yield trade
            except (websockets.exceptions.ConnectionClosed, OSError) as e:
                log.warning(
                    "Coinbase WS disconnect (%s); reconnecting in %.1fs",
                    e,
                    backoff,
                )
                await self.close()
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, backoff_max)
