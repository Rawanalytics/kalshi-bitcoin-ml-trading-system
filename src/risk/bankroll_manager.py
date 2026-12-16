"""Dynamic bankroll tracker for the v12 strategy.

current = starting + realized_pnl_since_start

realized_pnl is sourced from SettlementsStore (settlements table + fills join).
Replaces the earlier cycle_summary-based stub which never actually fired
because the cycle_summary table was never populated.

Provides:
- current(): live bankroll value in USD
- effective_kelly_multiplier(): soft de-risk after losses, capped at 1.0
- is_below_hard_halt(): True if drawdown crossed hard threshold (e.g. 30%)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)


@dataclass
class BankrollManagerConfig:
    starting_usd: float = 100.0
    paper_trade_db: Path = field(default_factory=lambda: Path("data/paper_trade.sqlite"))
    cache_ttl_seconds: float = 30.0
    # PAPER MODE DEFAULT: 0.0 (disabled). Real money must set to 0.70.
    hard_halt_pct: float = 0.0    # paper: disabled; real money: 0.70
    # PAPER MODE DEFAULT: True (sizing floored at starting, paper losses dont shrink sizing).
    # Real money must set to False to allow compound shrinkage/growth.
    sizing_floor_at_starting: bool = True
    strategy_name: str = "v12_model"


class BankrollManager:
    def __init__(
        self,
        cfg: Optional[BankrollManagerConfig] = None,
        settlements_store=None,
    ):
        self.cfg = cfg or BankrollManagerConfig()
        if settlements_store is None:
            from src.storage.settlements_store import (
                SettlementsStore, SettlementsStoreConfig,
            )
            settlements_store = SettlementsStore(SettlementsStoreConfig(
                paper_trade_db=self.cfg.paper_trade_db,
            ))
        self._settlements = settlements_store
        self._cache_value: Optional[float] = None
        self._cache_ts: float = 0.0

    def current(self) -> float:
        now = time.time()
        if (self._cache_value is not None
                and now - self._cache_ts < self.cfg.cache_ttl_seconds):
            return self._cache_value

        try:
            realized_cents = self._settlements.realized_pnl_cents(
                strategy_name=self.cfg.strategy_name,
            )
            value = self.cfg.starting_usd + realized_cents / 100.0
        except Exception as exc:
            log.warning(
                "BM: current() failed: %s -- falling back to starting bankroll", exc,
            )
            value = self.cfg.starting_usd

        self._cache_value = value
        self._cache_ts = now
        return value

    def sizing_bankroll(self) -> float:
        """Bankroll for position sizing. Floored at starting when sizing_floor_at_starting."""
        cur = self.current()
        if self.cfg.sizing_floor_at_starting:
            return max(self.cfg.starting_usd, cur)
        return cur

    def effective_kelly_multiplier(self) -> float:
        try:
            cur = self.current()
            if self.cfg.starting_usd <= 0:
                return 1.0
            return max(0.0, min(1.0, cur / self.cfg.starting_usd))  # clamp [0,1]
        except Exception as exc:
            log.warning("BM: kelly multiplier failed: %s -- returning 1.0", exc)
            return 1.0

    def is_below_hard_halt(self) -> bool:
        try:
            return self.current() < self.cfg.starting_usd * self.cfg.hard_halt_pct
        except Exception as exc:
            log.warning("BM: hard halt check failed: %s -- returning False", exc)
            return False

    def invalidate_cache(self) -> None:
        self._cache_value = None
        self._cache_ts = 0.0
        self._settlements.invalidate_cache()
