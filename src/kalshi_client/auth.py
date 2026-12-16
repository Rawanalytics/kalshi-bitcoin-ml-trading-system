"""RSA-PSS request signing for the Kalshi API.

Spec: every authenticated REST request includes three headers:
    KALSHI-ACCESS-KEY        - the API Key UUID.
    KALSHI-ACCESS-TIMESTAMP  - unix epoch in milliseconds.
    KALSHI-ACCESS-SIGNATURE  - base64(RSA-PSS-SHA256(timestamp + METHOD + path)).

The signed message is the literal concatenation of:
    str(timestamp_ms) + uppercase HTTP method + URL path (no query string)

Example:
    msg = "1715000000000" + "GET" + "/trade-api/v2/portfolio/balance"

Padding: PSS with MGF1(SHA256) and salt length = digest length.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa


class KalshiSigner:
    """Loads an RSA private key once and signs request strings on demand."""

    def __init__(self, private_key_path: Path):
        self._key = self._load_private_key(private_key_path)

    @staticmethod
    def _load_private_key(path: Path) -> rsa.RSAPrivateKey:
        with path.open("rb") as f:
            key = serialization.load_pem_private_key(f.read(), password=None)
        if not isinstance(key, rsa.RSAPrivateKey):
            raise TypeError(
                f"Expected RSA private key in {path}, got {type(key).__name__}"
            )
        return key

    @staticmethod
    def now_ms() -> int:
        return int(time.time() * 1000)

    def sign(self, timestamp_ms: int, method: str, path: str) -> str:
        """Return the base64-encoded RSA-PSS signature for one request.

        :param timestamp_ms: integer ms-precision unix epoch.
        :param method: HTTP method, will be uppercased.
        :param path: URL path including the API prefix, e.g. '/trade-api/v2/markets'.
                     Must NOT include the query string or scheme/host.
        """
        message = f"{timestamp_ms}{method.upper()}{path}".encode("utf-8")
        signature = self._key.sign(
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=hashes.SHA256.digest_size,
            ),
            hashes.SHA256(),
        )
        return base64.b64encode(signature).decode("ascii")

    def headers(self, api_key_id: str, method: str, path: str) -> dict[str, str]:
        """Build the three Kalshi auth headers for this request."""
        ts = self.now_ms()
        return {
            "KALSHI-ACCESS-KEY": api_key_id,
            "KALSHI-ACCESS-TIMESTAMP": str(ts),
            "KALSHI-ACCESS-SIGNATURE": self.sign(ts, method, path),
        }
