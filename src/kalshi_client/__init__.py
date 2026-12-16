"""Authenticated client for the Kalshi trade API.

Submodules:
    auth      -- RSA-PSS request signing per Kalshi spec.
    rest      -- Async REST wrappers (markets, events, orders, portfolio).
    websocket -- Async WebSocket subscriber (orderbook, trades, fills).
    config    -- Environment + key loading.
    errors    -- Exception types (zero deps).

Lazy attribute access via PEP 562 - importing this package does NOT load
httpx until you actually access KalshiREST or load_config. This keeps unit
tests that only need KalshiAPIError (from errors.py) from dragging in the
HTTP stack as a transitive import. Callers using
`from src.kalshi_client import KalshiREST` keep working unchanged.
"""

__all__ = [
    "KalshiAPIError",
    "KalshiConfig",
    "KalshiREST",
    "KalshiSigner",
    "load_config",
]


def __getattr__(name: str):
    # PEP 562 - module-level __getattr__ runs on attribute miss.
    if name == "KalshiSigner":
        from src.kalshi_client.auth import KalshiSigner
        return KalshiSigner
    if name == "KalshiConfig":
        from src.kalshi_client.config import KalshiConfig
        return KalshiConfig
    if name == "load_config":
        from src.kalshi_client.config import load_config
        return load_config
    if name == "KalshiREST":
        from src.kalshi_client.rest import KalshiREST
        return KalshiREST
    if name == "KalshiAPIError":
        from src.kalshi_client.errors import KalshiAPIError
        return KalshiAPIError
    raise AttributeError(f"module 'src.kalshi_client' has no attribute {name!r}")
