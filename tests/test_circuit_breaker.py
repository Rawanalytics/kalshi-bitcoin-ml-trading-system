"""Tests for src.risk.circuit_breaker.

Covers: tiers 2, 3 and 4, audit table writes, defensive failure modes,
tier precedence, strategy filtering, time-window filtering.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

from src.risk.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
    Decision,
)


# ===== Fixtures =====

@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    """Create a fresh paper_trade.sqlite with the fills schema."""
    db_path = tmp_path / "test.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS fills (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            ts            TEXT    NOT NULL,
            market_ticker TEXT    NOT NULL,
            side          TEXT    NOT NULL,
            action        TEXT    NOT NULL,
            contracts     INTEGER NOT NULL,
            price_cents   INTEGER NOT NULL,
            fee_cents     REAL    NOT NULL,
            is_maker      INTEGER NOT NULL,
            reason        TEXT,
            strategy      TEXT
        );
    """)
    conn.commit()
    conn.close()
    return db_path


@pytest.fixture
def base_cfg(tmp_db: Path, tmp_path: Path) -> CircuitBreakerConfig:
    """Permissive default config for tests, using tmp paths so we don't
    touch any real DB or filesystem state."""
    return CircuitBreakerConfig(
        daily_exposure_threshold_usd=10.0,
        rolling_exposure_threshold_usd=50.0,
        rolling_window_days=7,
        halt_sentinel_path=tmp_path / "HALT",
        paper_trade_db=tmp_db,
        strategy_name="v12_model",
        warning_pct=0.50,
        warning_log_throttle_sec=0,  # disable throttle for tests
    )


def _insert_fill(
    db_path: Path,
    ts_iso: str,
    contracts: int,
    price_cents: int,
    fee_cents: float = 0.0,
    strategy: str = "v12_model",
) -> None:
    """Helper: insert one fill row."""
    conn = sqlite3.connect(db_path)
    conn.execute(
        """INSERT INTO fills (ts, market_ticker, side, action, contracts,
                              price_cents, fee_cents, is_maker, reason, strategy)
           VALUES (?, 'TEST', 'yes', 'buy', ?, ?, ?, 0, '', ?)""",
        (ts_iso, contracts, price_cents, fee_cents, strategy),
    )
    conn.commit()
    conn.close()


# ===== Tier 4 (sentinel) =====

def test_tier4_no_sentinel_allows(base_cfg):
    cb = CircuitBreaker(base_cfg)
    result = cb.check()
    assert result.decision == Decision.ALLOW
    assert result.tier == 0


def test_tier4_sentinel_present_halts(base_cfg):
    base_cfg.halt_sentinel_path.touch()
    cb = CircuitBreaker(base_cfg)
    result = cb.check()
    assert result.is_halt
    assert result.tier == 4
    assert "sentinel" in result.reason.lower()


# ===== Tier 2 (daily exposure) =====

def test_tier2_under_threshold_allows(base_cfg):
    today = datetime.now(timezone.utc).isoformat()
    # 10 contracts @ 50c = 500 cents = $5 (under $10 threshold)
    _insert_fill(base_cfg.paper_trade_db, today, contracts=10, price_cents=50)
    cb = CircuitBreaker(base_cfg)
    assert cb.check().decision == Decision.ALLOW


def test_tier2_over_threshold_halts(base_cfg):
    today = datetime.now(timezone.utc).isoformat()
    # 30 contracts @ 50c = 1500 cents = $15 (over $10 threshold)
    _insert_fill(base_cfg.paper_trade_db, today, contracts=30, price_cents=50)
    cb = CircuitBreaker(base_cfg)
    result = cb.check()
    assert result.is_halt
    assert result.tier == 2


def test_tier2_includes_fees(base_cfg):
    today = datetime.now(timezone.utc).isoformat()
    # 18 contracts @ 50c = $9 base, + $2 fees = $11 total (over $10 threshold)
    _insert_fill(
        base_cfg.paper_trade_db, today,
        contracts=18, price_cents=50, fee_cents=200.0,
    )
    cb = CircuitBreaker(base_cfg)
    result = cb.check()
    assert result.is_halt
    assert result.tier == 2


def test_tier2_old_fill_doesnt_count(base_cfg):
    # Fill from yesterday - should NOT count toward today's exposure
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    _insert_fill(base_cfg.paper_trade_db, yesterday, contracts=30, price_cents=50)
    cb = CircuitBreaker(base_cfg)
    result = cb.check()
    # Tier 2 should NOT fire (yesterday's fill is outside today's window)
    # Tier 3 should NOT fire either ($15 < $50 rolling threshold)
    assert result.decision == Decision.ALLOW


# ===== Tier 3 (rolling 7-day) =====

def test_tier3_rolling_halt(base_cfg):
    """Multiple sub-daily-threshold fills accumulate over rolling window."""
    # Use a config where daily is high but rolling is low
    cfg = CircuitBreakerConfig(
        daily_exposure_threshold_usd=100.0,  # high, won't fire
        rolling_exposure_threshold_usd=20.0,  # low, will fire on accumulation
        rolling_window_days=7,
        halt_sentinel_path=base_cfg.halt_sentinel_path,
        paper_trade_db=base_cfg.paper_trade_db,
        strategy_name=base_cfg.strategy_name,
        warning_log_throttle_sec=0,
    )
    # Two days of $15 fills = $30 cumulative (over $20 rolling threshold)
    day1 = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    day2 = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    _insert_fill(cfg.paper_trade_db, day1, contracts=30, price_cents=50)
    _insert_fill(cfg.paper_trade_db, day2, contracts=30, price_cents=50)

    cb = CircuitBreaker(cfg)
    result = cb.check()
    assert result.is_halt
    assert result.tier == 3


def test_tier3_outside_window_doesnt_count(base_cfg):
    """Fills older than rolling_window_days should not be counted."""
    cfg = CircuitBreakerConfig(
        daily_exposure_threshold_usd=100.0,
        rolling_exposure_threshold_usd=10.0,
        rolling_window_days=7,
        halt_sentinel_path=base_cfg.halt_sentinel_path,
        paper_trade_db=base_cfg.paper_trade_db,
        strategy_name=base_cfg.strategy_name,
        warning_log_throttle_sec=0,
    )
    # Fill from 10 days ago - outside 7-day window
    old = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    _insert_fill(cfg.paper_trade_db, old, contracts=40, price_cents=50)  # $20
    cb = CircuitBreaker(cfg)
    assert cb.check().decision == Decision.ALLOW


# ===== Tier precedence =====

def test_tier4_takes_precedence_over_tier2(base_cfg):
    """If both Tier 4 and Tier 2 would fire, Tier 4 should be reported."""
    today = datetime.now(timezone.utc).isoformat()
    _insert_fill(base_cfg.paper_trade_db, today, contracts=30, price_cents=50)
    base_cfg.halt_sentinel_path.touch()
    cb = CircuitBreaker(base_cfg)
    result = cb.check()
    assert result.is_halt
    assert result.tier == 4  # checked first


# ===== Strategy filtering =====

def test_other_strategy_fills_dont_count(base_cfg):
    """Fills from a different strategy_name should not contribute."""
    today = datetime.now(timezone.utc).isoformat()
    _insert_fill(
        base_cfg.paper_trade_db, today,
        contracts=40, price_cents=50, strategy="other_strategy",
    )
    cb = CircuitBreaker(base_cfg)
    assert cb.check().decision == Decision.ALLOW


# ===== Audit table =====

def test_audit_table_created(base_cfg):
    """Instantiating CircuitBreaker should create the audit table."""
    CircuitBreaker(base_cfg)
    conn = sqlite3.connect(base_cfg.paper_trade_db)
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()]
    conn.close()
    assert "circuit_breaker_events" in tables


def test_audit_event_logged_on_halt(base_cfg):
    today = datetime.now(timezone.utc).isoformat()
    _insert_fill(base_cfg.paper_trade_db, today, contracts=30, price_cents=50)
    cb = CircuitBreaker(base_cfg)
    cb.check()  # triggers Tier 2 halt
    conn = sqlite3.connect(base_cfg.paper_trade_db)
    rows = conn.execute(
        "SELECT tier, kind FROM circuit_breaker_events WHERE kind='halt'"
    ).fetchall()
    conn.close()
    assert any(r[0] == 2 for r in rows)


def test_audit_event_logged_on_warning(base_cfg):
    """If exposure crosses warning_pct of threshold but not halt, a warning
    audit event should be logged."""
    today = datetime.now(timezone.utc).isoformat()
    # $6 fill (over warning at $5, under halt at $10)
    _insert_fill(base_cfg.paper_trade_db, today, contracts=12, price_cents=50)
    cb = CircuitBreaker(base_cfg)
    result = cb.check()
    assert result.decision == Decision.ALLOW
    conn = sqlite3.connect(base_cfg.paper_trade_db)
    rows = conn.execute(
        "SELECT tier, kind FROM circuit_breaker_events WHERE kind='warning'"
    ).fetchall()
    conn.close()
    assert any(r[0] == 2 for r in rows)


# ===== Defensive failure modes =====

def test_missing_db_doesnt_crash(tmp_path):
    """If the paper_trade.sqlite doesn't exist, check() should not raise."""
    cfg = CircuitBreakerConfig(
        paper_trade_db=tmp_path / "nonexistent.sqlite",
        halt_sentinel_path=tmp_path / "HALT",
    )
    # Should be able to instantiate (creates the file) and check
    cb = CircuitBreaker(cfg)
    result = cb.check()
    # No fills, no sentinel, no halt
    assert result.decision == Decision.ALLOW


def test_missing_fills_table_doesnt_crash(tmp_path):
    """If the DB exists but lacks the fills table, check() should still work
    (errors caught defensively)."""
    db_path = tmp_path / "empty.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE foo (id INTEGER)")
    conn.commit()
    conn.close()
    cfg = CircuitBreakerConfig(
        paper_trade_db=db_path,
        halt_sentinel_path=tmp_path / "HALT",
    )
    cb = CircuitBreaker(cfg)
    result = cb.check()
    # Should not raise; should return ALLOW since the tier 2/3 checks fail
    # defensively and tier 4 sentinel doesn't exist
    assert result.decision == Decision.ALLOW
