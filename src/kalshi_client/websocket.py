"""Async WebSocket subscriber for Kalshi market data.

Channels we care about:
    - orderbook_delta: bid/ask changes per ticker.
    - trade:           prints (executed trades), useful for tape-reading models.
    - fill:            our own fills (for live + paper engines).
    - ticker_v2:       lightweight last-price / status updates.

Auth: the WebSocket connection uses the same RSA-PSS scheme as REST. The signed
message is timestamp + 'GET' + ws_path (per current Kalshi spec).

Usage:
    async with KalshiWebSocket(cfg) as ws:
        await ws.subscribe(["orderbook_delta"], market_tickers=["KXBTC15M-26APR291345"])
        async for msg in ws:
            ...
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import websockets

from src.kalshi_client.auth import KalshiSigner
from src.kalshi_client.config import KalshiConfig

log = logging.getLogger(__name__)

# Path used for signing the WS upgrade.
WS_SIGN_PATH = "/trade-api/ws/v2"


class KalshiWebSocket:
    def __init__(self, config: KalshiConfig):
        self._cfg = config
        self._signer = KalshiSigner(config.private_key_path)
        # Type as Any because the websockets library renamed its protocol class
        # across versions; we don't depend on the type for anything here.
        self._ws: Any = None
        self._command_id = 0

    async def __aenter__(self) -> "KalshiWebSocket":
        await self.connect()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    async def connect(self) -> None:
        headers = self._signer.headers(self._cfg.api_key_id, "GET", WS_SIGN_PATH)
        log.info("WS attempting connect to %s ...", self._cfg.ws_url)
        # websockets >=15 renamed extra_headers -> additional_headers.
        # Wrap in asyncio.wait_for so we surface a TimeoutError instead of
        # hanging indefinitely if the server doesn't respond.
        self._ws = await asyncio.wait_for(
            websockets.connect(
                self._cfg.ws_url,
                additional_headers=headers,
                ping_interval=20,
                ping_timeout=10,
                open_timeout=15,  # reject if connection isn't established within 15s
            ),
            timeout=20.0,
        )
        log.info("Kalshi WS connected (env=%s)", self._cfg.env)

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    def _next_id(self) -> int:
        self._command_id += 1
        return self._command_id

    async def subscribe(
        self,
        channels: list[str],
        *,
        market_tickers: list[str] | None = None,
    ) -> None:
        """Send a subscribe command. Channels: orderbook_delta, trade, fill, ticker_v2."""
        if self._ws is None:
            raise RuntimeError("WebSocket not connected")
        params: dict[str, Any] = {"channels": channels}
        if market_tickers is not None:
            params["market_tickers"] = market_tickers
        cmd = {"id": self._next_id(), "cmd": "subscribe", "params": params}
        await self._ws.send(json.dumps(cmd))

    async def __aiter__(self) -> AsyncIterator[dict[str, Any]]:
        if self._ws is None:
            raise RuntimeError("WebSocket not connected")
        try:
            async for raw in self._ws:
                try:
                    yield json.loads(raw)
                except json.JSONDecodeError:
                    log.warning("Bad WS frame (not JSON): %r", str(raw)[:200])
        except websockets.exceptions.ConnectionClosed:
            log.info("Kalshi WS connection closed")
            # IMPORTANT: clear self._ws so the outer reconnect loop knows to
            # establish a new connection instead of re-iterating on the dead
            # one (which would tight-loop spamming "connection closed").
            self._ws = None

    # --- convenience: auto-reconnecting iterator ----------------------------

    async def stream_with_reconnect(
        self,
        channels: list[str],
        *,
        market_tickers: list[str] | None = None,
        backoff_initial: float = 1.0,
        backoff_max: float = 60.0,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield messages forever, reconnecting on disconnect with exponential backoff.

        Use this in the live/paper-trade engines so we survive network blips
        without losing the bot's heartbeat.
        """
        backoff = backoff_initial
        while True:
            try:
                if self._ws is None:
                    await self.connect()
                await self.subscribe(channels, market_tickers=market_tickers)
                async for msg in self:
                    backoff = backoff_initial  # reset on any success
                    yield msg
                # Inner iter ended without exception (ConnectionClosed handled
                # silently in __aiter__). Loop back to reconnect.
                log.info("WS iterator ended (clean disconnect); reconnecting")
                await self.close()
                await asyncio.sleep(backoff_initial)
            except (
                websockets.exceptions.ConnectionClosed,
                OSError,
                asyncio.TimeoutError,
                websockets.exceptions.InvalidStatusCode,
                websockets.exceptions.InvalidHandshake,
            ) as e:
                log.warning("WS disconnect (%s); reconnecting in %.1fs", type(e).__name__, backoff)
                await self.close()
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, backoff_max)
            except Exception as e:
                # Last-resort catch-all: ANY other exception should not kill
                # the reconnect loop. Log it and retry with backoff so the
                # paper-trade engine doesn't silently lose Kalshi events overnight.
                log.warning(
                    "WS unexpected error (%s: %s); reconnecting in %.1fs",
                    type(e).__name__, e, backoff,
                )
                await self.close()
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, backoff_max)
