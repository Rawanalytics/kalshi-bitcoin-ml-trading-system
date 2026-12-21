"""Telegram notification helper for the Kalshi BTC engine.

Reads credentials from env vars TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.
Designed to fail silently: a Telegram outage MUST NOT bring down the engine.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

import urllib.parse
import urllib.request
import urllib.error

logger = logging.getLogger(__name__)

_TELEGRAM_API_BASE = "https://api.telegram.org"
_HTTP_TIMEOUT_SEC = 5.0
_MIN_INTERVAL_BETWEEN_MESSAGES_SEC = 0.5

_last_send_at: float = 0.0


def _get_credentials() -> Optional[tuple[str, str]]:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return None
    return token, chat_id


def notify(text: str, *, parse_mode: Optional[str] = None) -> bool:
    global _last_send_at

    creds = _get_credentials()
    if creds is None:
        logger.debug("Telegram credentials missing; skipping notify")
        return False

    token, chat_id = creds

    now = time.monotonic()
    elapsed = now - _last_send_at
    if elapsed < _MIN_INTERVAL_BETWEEN_MESSAGES_SEC:
        time.sleep(_MIN_INTERVAL_BETWEEN_MESSAGES_SEC - elapsed)

    url = f"{_TELEGRAM_API_BASE}/bot{token}/sendMessage"
    payload: dict[str, str] = {
        "chat_id": chat_id,
        "text": text[:4000],
        "disable_web_page_preview": "true",
    }
    if parse_mode:
        payload["parse_mode"] = parse_mode

    data = urllib.parse.urlencode(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_SEC) as resp:
            _last_send_at = time.monotonic()
            if 200 <= resp.status < 300:
                return True
            logger.warning("Telegram non-2xx: %s", resp.status)
            return False
    except urllib.error.HTTPError as e:
        logger.warning("Telegram HTTPError %s: %s", e.code, e.reason)
        return False
    except urllib.error.URLError as e:
        logger.warning("Telegram URLError: %s", e.reason)
        return False
    except Exception as e:
        logger.warning("Telegram unexpected error: %s", e)
        return False


def notify_engine_started(version: str = "v12") -> bool:
    return notify(f"[ENGINE UP] {version} engine started")


def notify_engine_stopped(reason: str = "shutdown") -> bool:
    return notify(f"[ENGINE DOWN] {reason}")


def notify_fill(*, ticker: str, side: str, contracts: int, price_cents: int, pred_p_no: Optional[float] = None) -> bool:
    msg = f"[FILL] {ticker} {side} x{contracts} @ {price_cents}c"
    if pred_p_no is not None:
        msg += f" (pred_p_no={pred_p_no:.3f})"
    return notify(msg)


def notify_halt(*, tier: int, reason: str) -> bool:
    return notify(f"[HALT T{tier}] {reason}")


def notify_daily_summary(*, date_utc: str, fills: int, realized_pnl_cents: int, bankroll_usd: float) -> bool:
    sign = "+" if realized_pnl_cents >= 0 else ""
    msg = f"[DAILY {date_utc}] {fills} fills | PnL {sign}{realized_pnl_cents/100:.2f} | bankroll ${bankroll_usd:.2f}"
    return notify(msg)


if __name__ == "__main__":
    ok = notify("[SMOKE TEST] Telegram notifier works.")
    print("sent:", ok)
