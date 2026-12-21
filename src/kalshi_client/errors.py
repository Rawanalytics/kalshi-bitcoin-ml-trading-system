"""Exception types for the Kalshi client.

Extracted from rest.py so that modules which only need to catch Kalshi
errors (e.g. src.execution.live for handling 4xx rejections) don't have to
import httpx + tenacity transitively. Keeps the dependency surface for
non-network code minimal - important for unit tests that mock the REST client.
"""

from __future__ import annotations


class KalshiAPIError(Exception):
    """Raised when Kalshi returns a non-success status."""

    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self.body = body
        super().__init__(f"Kalshi API {status}: {body[:300]}")
