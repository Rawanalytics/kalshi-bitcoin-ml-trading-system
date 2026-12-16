"""Configuration loading for the Kalshi client.

The bot supports two environments:
- demo (default until graduation): paper money against real prices.
- prod: live money. Only enabled after graduation criteria are met.

Credentials are loaded from environment variables (.env file via python-dotenv).
The private key is read from disk; we never log it or pass it across processes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEMO_BASE_URL = "https://demo-api.kalshi.co/trade-api/v2"
PROD_BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"

DEMO_WS_URL = "wss://demo-api.kalshi.co/trade-api/ws/v2"
PROD_WS_URL = "wss://api.elections.kalshi.com/trade-api/ws/v2"


@dataclass(frozen=True)
class KalshiConfig:
    """Resolved configuration for a single Kalshi environment."""

    env: str  # 'demo' or 'prod'
    api_key_id: str
    private_key_path: Path
    rest_base_url: str
    ws_url: str

    def __post_init__(self) -> None:
        if self.env not in {"demo", "prod"}:
            raise ValueError(f"env must be 'demo' or 'prod', got {self.env!r}")
        if not self.api_key_id:
            raise ValueError("api_key_id is empty")
        if not self.private_key_path.exists():
            raise FileNotFoundError(
                f"Kalshi private key not found at {self.private_key_path}. "
                "Generate one in Kalshi Settings -> API Keys, save the .pem there."
            )


def load_config(env: str | None = None) -> KalshiConfig:
    """Load Kalshi config from .env / environment variables.

    Defaults to KALSHI_ENV from the environment, falling back to 'demo' for safety.
    Pass env='prod' explicitly to load production credentials.
    """
    load_dotenv()

    env = env or os.getenv("KALSHI_ENV", "demo")

    if env == "prod":
        api_key_id = os.environ["KALSHI_API_KEY_ID"]
        private_key_path = Path(os.environ["KALSHI_PRIVATE_KEY_PATH"]).expanduser()
        rest_base = PROD_BASE_URL
        ws_url = PROD_WS_URL
    else:
        api_key_id = os.environ["KALSHI_DEMO_API_KEY_ID"]
        private_key_path = Path(os.environ["KALSHI_DEMO_PRIVATE_KEY_PATH"]).expanduser()
        rest_base = DEMO_BASE_URL
        ws_url = DEMO_WS_URL

    return KalshiConfig(
        env=env,
        api_key_id=api_key_id,
        private_key_path=private_key_path,
        rest_base_url=rest_base,
        ws_url=ws_url,
    )
