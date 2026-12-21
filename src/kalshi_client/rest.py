"""Async REST wrapper for the Kalshi trade API.

Only implements the endpoints we actually need for the BTC 15-min bot:
    - GET  /portfolio/balance
    - GET  /markets             (filter by event_ticker prefix KXBTC15M)
    - GET  /markets/{ticker}    (single market detail incl. strike, status)
    - GET  /markets/{ticker}/orderbook
    - POST /portfolio/orders    (place limit / market orders)
    - DELETE /portfolio/orders/{order_id}
    - GET  /portfolio/positions
    - GET  /portfolio/fills

All requests are signed via KalshiSigner and routed through a single httpx.AsyncClient.
Retries on 5xx + connection errors via tenacity. 4xx surface immediately as KalshiAPIError.
"""

from __future__ import annotations

import time
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.kalshi_client.auth import KalshiSigner
from src.kalshi_client.config import KalshiConfig
# Re-export KalshiAPIError from errors.py so existing
# `from src.kalshi_client.rest import KalshiAPIError` import sites keep working.
# The actual class definition lives in src.kalshi_client.errors so that modules
# which only need to catch the exception don't have to drag in httpx + tenacity.
from src.kalshi_client.errors import KalshiAPIError

__all__ = ["KalshiAPIError", "KalshiREST"]


class KalshiREST:
    """Async REST client. Use as: `async with KalshiREST(cfg) as api: ...`."""

    def __init__(self, config: KalshiConfig, *, timeout_s: float = 10.0):
        self._cfg = config
        self._signer = KalshiSigner(config.private_key_path)
        self._client = httpx.AsyncClient(
            base_url=config.rest_base_url,
            timeout=timeout_s,
        )

    # --- async context manager ----------------------------------------------

    async def __aenter__(self) -> "KalshiREST":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self._client.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    # --- low-level signed request -------------------------------------------

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> Any:
        """Sign + send a request, retrying on transient failures.

        path: URL path including the '/trade-api/v2' prefix used for signing.
              Note Kalshi signs the FULL path (including the API prefix), but
              httpx joins relative paths against base_url which already has the
              prefix. So we strip the prefix for the httpx call but keep it for signing.
        """
        # The signature must be computed against the path as Kalshi receives it,
        # which is the full /trade-api/v2/... path.
        if path.startswith("/trade-api/v2"):
            sign_path = path
            httpx_path = path[len("/trade-api/v2"):]
        else:
            sign_path = "/trade-api/v2" + path
            httpx_path = path

        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
            retry=retry_if_exception_type((httpx.TransportError,)),
            reraise=True,
        ):
            with attempt:
                headers = self._signer.headers(self._cfg.api_key_id, method, sign_path)
                resp = await self._client.request(
                    method,
                    httpx_path,
                    params=params,
                    json=json,
                    headers=headers,
                )

        if resp.status_code >= 400:
            raise KalshiAPIError(resp.status_code, resp.text)
        if not resp.content:
            return None
        return resp.json()

    # --- portfolio ----------------------------------------------------------

    async def get_balance(self) -> dict[str, Any]:
        return await self._request("GET", "/trade-api/v2/portfolio/balance")

    async def get_positions(self, *, ticker: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if ticker is not None:
            params["ticker"] = ticker
        return await self._request("GET", "/trade-api/v2/portfolio/positions", params=params)

    async def get_fills(self, *, ticker: str | None = None, limit: int = 100) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if ticker is not None:
            params["ticker"] = ticker
        return await self._request("GET", "/trade-api/v2/portfolio/fills", params=params)

    # --- markets ------------------------------------------------------------

    async def get_markets(
        self,
        *,
        event_ticker: str | None = None,
        series_ticker: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if event_ticker:
            params["event_ticker"] = event_ticker
        if series_ticker:
            params["series_ticker"] = series_ticker
        if status:
            params["status"] = status
        return await self._request("GET", "/trade-api/v2/markets", params=params)

    async def get_market(self, ticker: str) -> dict[str, Any]:
        return await self._request("GET", f"/trade-api/v2/markets/{ticker}")

    async def get_orderbook(self, ticker: str, depth: int = 5) -> dict[str, Any]:
        return await self._request(
            "GET",
            f"/trade-api/v2/markets/{ticker}/orderbook",
            params={"depth": depth},
        )

    # --- orders -------------------------------------------------------------

    async def create_order(
        self,
        *,
        ticker: str,
        side: str,           # 'yes' or 'no'
        action: str,         # 'buy' or 'sell'
        type_: str,          # 'limit' or 'market'
        count: int,
        client_order_id: str,
        yes_price: int | None = None,   # in cents (1-99) for limit orders on YES side
        no_price: int | None = None,    # in cents (1-99) for limit orders on NO side
        time_in_force: str | None = None,
    ) -> dict[str, Any]:
        """Place an order via Kalshi's V2 endpoint POST /portfolio/events/orders.

        Kalshi deprecated the v1 endpoint /portfolio/orders on 2026-06-19 (it
        returns 410 `deprecated_v1_order_endpoint`). V2 quotes everything from
        the YES book:
            side='bid' = buy YES,  side='ask' = sell YES.
        Buying NO == selling YES at price (1 - no_price); selling NO == buying
        YES at (1 - no_price). `count` and `price` are fixed-point decimal
        STRINGS; `time_in_force` + `self_trade_prevention_type` are required.

        The order is sent as `good_till_canceled` with a 30 second expiration,
        so a passive limit can rest and fill and nothing lingers after that.
        The `type_` and `time_in_force` arguments are accepted so that the
        callers did not have to change, and they are ignored."""
        # --- map legacy (side, action, yes/no price in cents) onto the YES book ---
        # YES-equivalent action: buy YES => bid, sell YES => ask.
        # buy NO == sell YES (ask);  sell NO == buy YES (bid).
        if side == "yes":
            v2_side = "bid" if action == "buy" else "ask"
            px_cents = yes_price
        elif side == "no":
            v2_side = "ask" if action == "buy" else "bid"
            px_cents = None if no_price is None else (100 - no_price)
        else:
            raise ValueError(f"create_order: invalid side {side!r}")
        if px_cents is None:
            raise ValueError("create_order: no price provided (need yes_price or no_price)")

        body: dict[str, Any] = {
            "ticker": ticker,
            "client_order_id": client_order_id,
            "side": v2_side,                       # 'bid' (buy YES) | 'ask' (sell YES)
            "count": str(int(count)),              # fixed-point count string
            "price": f"{px_cents / 100.0:.2f}",    # YES-side price in dollars, e.g. "0.35"
            # GTC + short expiration: a PASSIVE limit (the strategy bids inside
            # the spread) needs to REST to fill - IOC cancelled it before it
            # could. The expiration auto-cancels after ~30s so nothing lingers
            # untracked even if the legacy DELETE cancel is also deprecated; the
            # engine's poll + explicit cancel still clears it sooner when cancel
            # works.
            "time_in_force": "good_till_canceled",
            "expiration_time": int(time.time()) + 30,
            "self_trade_prevention_type": "taker_at_cross",
        }
        return await self._request("POST", "/trade-api/v2/portfolio/events/orders", json=body)

    async def cancel_order(self, order_id: str) -> dict[str, Any]:
        return await self._request("DELETE", f"/trade-api/v2/portfolio/orders/{order_id}")
