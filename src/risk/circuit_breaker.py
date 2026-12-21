"""Kill switches for the v12 strategy (tiers 2 to 6).

Tier 1 (per-trade cap) lives in src/strategies/helpers.py.

Tier 2: daily gross exposure cap (anti-runaway)
Tier 3: rolling 7-day gross exposure cap (anti-slow-runaway)
Tier 4: manual HALT sentinel file at data/HALT
Tier 5: daily realized loss as a fraction of the bankroll
Tier 6: rolling realized loss as a fraction of the bankroll

Tiers 2 and 3 use GROSS fill cost (price_cents * contracts + fee_cents), not
realized PnL. Gross exposure is a conservative proxy for loss and catches
runaway-bug failure modes (engine spamming intents, sizing too aggressively).

Any internal failure (DB locked, sentinel path wrong, SQL error) logs a
warning and returns ALLOW. The engine never halts because of a kill-switch
bug.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from enum import Enum
from pathlib import Path

log = logging.getLogger(__name__)

try:
    from src.notifications.telegram import notify_halt as _notify_halt
except Exception:
    def _notify_halt(*a, **k):
        return False


class Decision(Enum):
    ALLOW = "allow"
    HALT = "halt"


@dataclass(frozen=True)
class CircuitBreakerResult:
    decision: Decision
    tier: int = 0
    reason: str = ""

    @property
    def is_halt(self) -> bool:
        return self.decision == Decision.HALT


@dataclass
class CircuitBreakerConfig:
    """Paper-mode defaults are permissive - normal paper operation should
    never trigger halts. The live configuration tightens them through the
    CB_* environment variables.

    The default thresholds are in absolute USD. The engine's expected gross
    spend with $10 per-market cap and all-sessions is roughly $100-300/day.
    Defaults below are well above that to act as anti-runaway only. In live
    mode the thresholds are percentages of the bankroll (see __post_init__).
    """
    daily_exposure_threshold_usd: float = 5000.0
    rolling_exposure_threshold_usd: float = 50000.0
    rolling_window_days: int = 7
    halt_sentinel_path: Path = field(default_factory=lambda: Path("data/HALT"))
    paper_trade_db: Path = field(default_factory=lambda: Path("data/paper_trade.sqlite"))
    strategy_name: str = "v12_model"
    warning_pct: float = 0.50
    warning_log_throttle_sec: int = 300
    # Tier 5/6 realized-PnL thresholds (as fraction of starting bankroll).
    # Defaults are paper-loose so paper data collection isnt blocked.
    # LIVE MODE: tighten to 0.05 / 0.10 via CB_DAILY_LOSS_PCT and
    # CB_ROLLING_LOSS_PCT env vars (added on 2026-06-12). The env vars
    # take precedence over these defaults, so live `.env` should set:
    #     CB_DAILY_LOSS_PCT=0.05      # Tier 5 fires at -$5 daily on $100 bankroll
    #     CB_ROLLING_LOSS_PCT=0.10    # Tier 6 fires at -$10 weekly on $100 bankroll
    # Safety gap found at the first live deploy on 2026-06-11: with paper-loose
    # values, Tier 5/6 NEVER fire on a $100 bankroll (need -$100 / -$150 loss).
    # The env-var override is read in __post_init__ below.
    daily_loss_pct: float = 1.00         # paper default; live overrides via env
    rolling_loss_pct: float = 1.50       # paper default; live overrides via env
    starting_bankroll_usd: float = 100.0 # static fallback ratio base (see below)
    # Adaptive base (2026-06-20): when a bankroll_provider is wired (live mode),
    # ALL pct-based tiers recompute thresholds off the LIVE balance each check
    # instead of the frozen starting_bankroll_usd. These store the exposure
    # MULTIPLIERS (from CB_*_EXPOSURE_PCT) so Tier 2/3 can recompute live too;
    # Tier 5/6 already recompute from *_loss_pct at check time. None = absolute
    # fallback (paper / env unset).
    daily_exposure_pct: float | None = None
    rolling_exposure_pct: float | None = None

    def __post_init__(self) -> None:
        """Allow env-var override of Tier 2/3/5/6 thresholds for
        live mode. Dataclass post-init hook.

        Tier 5/6 (loss percentages): CB_DAILY_LOSS_PCT, CB_ROLLING_LOSS_PCT.
            Direct ratio of starting bankroll (e.g. 0.10 = 10% trip point).

        Tier 2/3 (gross exposure thresholds): CB_DAILY_EXPOSURE_PCT,
            CB_ROLLING_EXPOSURE_PCT. Multiplier on starting bankroll
            (e.g. 5.0 = 500% = 5x bankroll daily exposure ceiling).
            For $100 bankroll + DAILY=5.0: trip at $500 daily gross exposure.
            For $250 bankroll + DAILY=5.0: trip at $1250 daily gross exposure.
        """
        import os as _os

        # --- Starting bankroll override (ratio base for Tier 5/6 AND Tier 2/3) ---
        # Calibrate the loss/exposure thresholds to the REAL deployed bankroll.
        # Fixes 2026-06-17 bug: the CB used a stale default bankroll, so the
        # Tier 5 threshold was about 5x too loose for the real bankroll.
        # Set CB_STARTING_BANKROLL_USD in the live env to the current
        # bankroll. Must run BEFORE the Tier 2/3 threshold computation below.
        _raw_bank = _os.environ.get("CB_STARTING_BANKROLL_USD")
        if _raw_bank:
            try:
                _bv = float(_raw_bank)
                if _bv > 0:
                    _old_bank = self.starting_bankroll_usd
                    object.__setattr__(self, "starting_bankroll_usd", _bv)
                    log.info("CB: starting_bankroll_usd override applied: %.2f -> %.2f (env var)",
                             _old_bank, _bv)
                else:
                    log.warning("CB: CB_STARTING_BANKROLL_USD=%s must be positive; ignoring", _bv)
            except ValueError:
                log.warning("CB: CB_STARTING_BANKROLL_USD=%r is not a number; ignoring", _raw_bank)

        # Tier 5/6: ratio of starting bankroll (existing behavior)
        for env_var, attr_name in (
            ("CB_DAILY_LOSS_PCT", "daily_loss_pct"),
            ("CB_ROLLING_LOSS_PCT", "rolling_loss_pct"),
        ):
            raw = _os.environ.get(env_var)
            if not raw:
                continue
            try:
                v = float(raw)
            except ValueError:
                log.warning("CB: %s=%r is not a number; ignoring (using default %.2f)",
                            env_var, raw, getattr(self, attr_name))
                continue
            if v <= 0:
                log.warning("CB: %s=%s must be positive; ignoring (using default %.2f)",
                            env_var, v, getattr(self, attr_name))
                continue
            old = getattr(self, attr_name)
            object.__setattr__(self, attr_name, v)
            log.info("CB: %s override applied: %.4f -> %.4f (env var)",
                     attr_name, old, v)

        # Tier 2/3: multiplier on bankroll. Store BOTH the absolute (static
        # fallback) AND the multiplier, so check() can recompute off the LIVE
        # balance when a bankroll_provider is wired (see _effective_bankroll).
        for env_var, abs_attr, pct_attr in (
            ("CB_DAILY_EXPOSURE_PCT", "daily_exposure_threshold_usd", "daily_exposure_pct"),
            ("CB_ROLLING_EXPOSURE_PCT", "rolling_exposure_threshold_usd", "rolling_exposure_pct"),
        ):
            raw = _os.environ.get(env_var)
            if not raw:
                continue
            try:
                pct = float(raw)
            except ValueError:
                log.warning("CB: %s=%r is not a number; ignoring (using default $%.2f)",
                            env_var, raw, getattr(self, abs_attr))
                continue
            if pct <= 0:
                log.warning("CB: %s=%s must be positive; ignoring (using default $%.2f)",
                            env_var, pct, getattr(self, abs_attr))
                continue
            old_threshold = getattr(self, abs_attr)
            new_threshold = pct * self.starting_bankroll_usd
            object.__setattr__(self, abs_attr, new_threshold)
            object.__setattr__(self, pct_attr, pct)
            log.info("CB: %s override applied: $%.2f -> $%.2f (pct=%.2f x bankroll=$%.2f)",
                     abs_attr, old_threshold, new_threshold, pct, self.starting_bankroll_usd)


class CircuitBreaker:
    """4-tier circuit breaker for v12 strategy safety.

    Usage:
        cb = CircuitBreaker()  # uses defaults
        result = cb.check()
        if result.is_halt:
            log.warning("Halted by tier %d: %s", result.tier, result.reason)
            return []  # don't emit intent
    """

    def __init__(self, cfg: CircuitBreakerConfig | None = None, settlements_store=None):
        self.cfg = cfg or CircuitBreakerConfig()
        if settlements_store is None:
            from src.storage.settlements_store import (
                SettlementsStore, SettlementsStoreConfig,
            )
            settlements_store = SettlementsStore(SettlementsStoreConfig(
                paper_trade_db=self.cfg.paper_trade_db,
            ))
        self._settlements = settlements_store
        self._last_warning_ts: dict[int, float] = {}
        self._halt_state: dict[int, bool] = {}
        self._bankroll_provider = None  # set by engine via set_bankroll_provider
        self._init_audit_table()

    def set_bankroll_provider(self, provider) -> None:
        """Wire a callable returning the CURRENT balance (USD) so every pct-based
        tier (2/3/5/6) recomputes its threshold off the LIVE balance each check.
        Unwired -> fall back to cfg.starting_bankroll_usd (prior behavior)."""
        self._bankroll_provider = provider

    def _effective_bankroll(self) -> float:
        """Live balance if a provider is wired AND returns a positive number;
        else the static cfg.starting_bankroll_usd. Provider errors never
        propagate - safety code must not crash on a balance probe."""
        if self._bankroll_provider is not None:
            try:
                b = self._bankroll_provider()
            except Exception:
                b = None
            if b is not None and b > 0:
                return float(b)
        return self.cfg.starting_bankroll_usd

    def _init_audit_table(self) -> None:
        try:
            with sqlite3.connect(self.cfg.paper_trade_db) as conn:
                conn.executescript("""
                    CREATE TABLE IF NOT EXISTS circuit_breaker_events (
                        id        INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts        TEXT    NOT NULL,
                        tier      INTEGER NOT NULL,
                        kind      TEXT    NOT NULL,
                        metric    REAL    NOT NULL,
                        threshold REAL    NOT NULL,
                        reason    TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_cb_ts ON circuit_breaker_events(ts);
                    CREATE INDEX IF NOT EXISTS idx_cb_tier ON circuit_breaker_events(tier);
                """)
                conn.commit()
        except Exception as exc:
            log.warning("CB: audit table init failed: %s", exc)

    def _log_event(self, tier: int, kind: str, metric: float,
                   threshold: float, reason: str) -> None:
        try:
            with sqlite3.connect(self.cfg.paper_trade_db) as conn:
                conn.execute(
                    """INSERT INTO circuit_breaker_events
                       (ts, tier, kind, metric, threshold, reason)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (datetime.now(timezone.utc).isoformat(),
                     tier, kind, metric, threshold, reason),
                )
                conn.commit()
        except Exception as exc:
            log.warning("CB: failed to log event tier=%d kind=%s: %s",
                        tier, kind, exc)

    def check(self) -> CircuitBreakerResult:
        """Run all tier checks. Returns first halt encountered, or ALLOW."""
        # Tier 4 first (cheapest, no DB query needed)
        try:
            if self._tier4_check():
                reason = f"Manual halt sentinel present: {self.cfg.halt_sentinel_path}"
                self._on_halt_transition(4, reason)
                return CircuitBreakerResult(Decision.HALT, tier=4, reason=reason)
            else:
                self._on_resolve_transition(4, "Manual halt sentinel removed")
        except Exception as exc:
            log.warning("CB Tier 4 failed: %s -- allowing", exc)

        try:
            result = self._tier2_check()
            if result.is_halt:
                return result
        except Exception as exc:
            log.warning("CB Tier 2 failed: %s -- allowing", exc)

        try:
            result = self._tier3_check()
            if result.is_halt:
                return result
        except Exception as exc:
            log.warning("CB Tier 3 failed: %s -- allowing", exc)

        try:
            result = self._tier5_check()
            if result.is_halt:
                return result
        except Exception as exc:
            log.warning("CB Tier 5 failed: %s -- allowing", exc)

        try:
            result = self._tier6_check()
            if result.is_halt:
                return result
        except Exception as exc:
            log.warning("CB Tier 6 failed: %s -- allowing", exc)

        return CircuitBreakerResult(Decision.ALLOW)

    def _tier4_check(self) -> bool:
        return self.cfg.halt_sentinel_path.exists()

    def _query_exposure_since(self, since_iso: str) -> float:
        """Sum of gross fill cost in dollars: (price_cents * contracts + fee_cents) / 100."""
        with sqlite3.connect(self.cfg.paper_trade_db) as conn:
            row = conn.execute(
                """SELECT COALESCE(SUM(price_cents * contracts + fee_cents), 0)
                   FROM fills WHERE ts >= ? AND strategy = ?""",
                (since_iso, self.cfg.strategy_name),
            ).fetchone()
        cents = float(row[0])
        return cents / 100.0

    def _tier2_check(self) -> CircuitBreakerResult:
        today_start = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0)
        exposure = self._query_exposure_since(today_start.isoformat())
        base = self._effective_bankroll()
        threshold = (self.cfg.daily_exposure_pct * base
                     if self.cfg.daily_exposure_pct is not None
                     else self.cfg.daily_exposure_threshold_usd)
        warning_at = threshold * self.cfg.warning_pct

        if exposure >= threshold:
            reason = (f"Daily exposure ${exposure:.2f} crossed threshold "
                      f"${threshold:.2f}")
            self._on_halt_transition(2, reason)
            return CircuitBreakerResult(Decision.HALT, tier=2, reason=reason)
        else:
            self._on_resolve_transition(2, f"Daily exposure ${exposure:.2f} back below ${threshold:.2f}")
        if exposure >= warning_at and False:  # warning path disabled; rolled into resolve
            pass
        elif exposure >= warning_at:
            if self._should_log_warning(2):
                msg = (f"Tier 2 warning: daily exposure ${exposure:.2f} at "
                       f"{(exposure/threshold)*100:.0f}% of halt threshold "
                       f"${threshold:.2f}")
                log.warning("CB %s", msg)
                self._log_event(2, "warning", exposure, threshold, msg)

        return CircuitBreakerResult(Decision.ALLOW)

    def _tier3_check(self) -> CircuitBreakerResult:
        window_start = datetime.now(timezone.utc) - timedelta(
            days=self.cfg.rolling_window_days)
        exposure = self._query_exposure_since(window_start.isoformat())
        base = self._effective_bankroll()
        threshold = (self.cfg.rolling_exposure_pct * base
                     if self.cfg.rolling_exposure_pct is not None
                     else self.cfg.rolling_exposure_threshold_usd)
        warning_at = threshold * self.cfg.warning_pct

        if exposure >= threshold:
            reason = (f"{self.cfg.rolling_window_days}-day exposure "
                      f"${exposure:.2f} crossed threshold ${threshold:.2f}")
            self._on_halt_transition(3, reason)
            return CircuitBreakerResult(Decision.HALT, tier=3, reason=reason)
        else:
            self._on_resolve_transition(3, f"7-day exposure ${exposure:.2f} back below ${threshold:.2f}")
        if exposure >= warning_at and False:  # warning path disabled; rolled into resolve
            pass
        elif exposure >= warning_at:
            if self._should_log_warning(3):
                msg = (f"Tier 3 warning: {self.cfg.rolling_window_days}-day "
                       f"exposure ${exposure:.2f} at "
                       f"{(exposure/threshold)*100:.0f}% of halt threshold "
                       f"${threshold:.2f}")
                log.warning("CB %s", msg)
                self._log_event(3, "warning", exposure, threshold, msg)

        return CircuitBreakerResult(Decision.ALLOW)

    def _on_halt_transition(self, tier: int, reason: str) -> None:
        """Edge-triggered: fires halt notification ONLY on first transition into halt."""
        if not self._halt_state.get(tier, False):
            _notify_halt(tier=tier, reason=reason)
            self._log_event(tier, "halt_start", 0.0, 0.0, reason)
            log.warning("CB Tier %d HALT START: %s", tier, reason)
        self._halt_state[tier] = True

    def _on_resolve_transition(self, tier: int, reason: str = "") -> None:
        """Edge-triggered: fires RESOLVED notification ONLY on transition out of halt."""
        if self._halt_state.get(tier, False):
            try:
                from src.notifications.telegram import notify as _notify_telegram
                _notify_telegram(f"[RESOLVED T{tier}] {reason or 'condition cleared'}")
            except Exception:
                pass
            self._log_event(tier, "halt_resolve", 0.0, 0.0, reason)
            log.info("CB Tier %d HALT RESOLVED: %s", tier, reason)
        self._halt_state[tier] = False

    def _tier5_check(self) -> "CircuitBreakerResult":
        """Daily realized-PnL loss limit. Halts if today's realized loss > daily_loss_pct * bankroll."""
        today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        realized_cents = self._settlements.realized_pnl_cents(
            since_iso=today_start.isoformat(),
            strategy_name=self.cfg.strategy_name,
        )
        realized_loss_usd = max(0.0, -realized_cents / 100.0)
        threshold_usd = self._effective_bankroll() * self.cfg.daily_loss_pct
        if realized_loss_usd >= threshold_usd:
            reason = (f"Daily realized loss ${realized_loss_usd:.2f} "
                      f"crossed threshold ${threshold_usd:.2f}")
            self._on_halt_transition(5, reason)
            return CircuitBreakerResult(Decision.HALT, tier=5, reason=reason)
        else:
            self._on_resolve_transition(
                5, f"Daily realized loss ${realized_loss_usd:.2f} back below ${threshold_usd:.2f}"
            )
        return CircuitBreakerResult(Decision.ALLOW)

    def _tier6_check(self) -> "CircuitBreakerResult":
        """Rolling 7-day realized-PnL loss limit. Halts if 7d realized loss > rolling_loss_pct * bankroll."""
        from datetime import timedelta as _td
        window_start = datetime.now(timezone.utc) - _td(days=self.cfg.rolling_window_days)
        realized_cents = self._settlements.realized_pnl_cents(
            since_iso=window_start.isoformat(),
            strategy_name=self.cfg.strategy_name,
        )
        realized_loss_usd = max(0.0, -realized_cents / 100.0)
        threshold_usd = self._effective_bankroll() * self.cfg.rolling_loss_pct
        if realized_loss_usd >= threshold_usd:
            reason = (f"{self.cfg.rolling_window_days}-day realized loss "
                      f"${realized_loss_usd:.2f} crossed threshold ${threshold_usd:.2f}")
            self._on_halt_transition(6, reason)
            return CircuitBreakerResult(Decision.HALT, tier=6, reason=reason)
        else:
            self._on_resolve_transition(
                6, f"7-day realized loss ${realized_loss_usd:.2f} back below ${threshold_usd:.2f}"
            )
        return CircuitBreakerResult(Decision.ALLOW)

    def _should_log_warning(self, tier: int) -> bool:
        """Throttle warning logs to once per warning_log_throttle_sec per tier."""
        now = datetime.now(timezone.utc).timestamp()
        last = self._last_warning_ts.get(tier, 0.0)
        if now - last >= self.cfg.warning_log_throttle_sec:
            self._last_warning_ts[tier] = now
            return True
        return False
