#!/usr/bin/env python3
"""Unit test: circuit-breaker thresholds adapt to the LIVE balance (2026-06-20).

Pct-based tiers now recompute off a wired bankroll_provider (live balance) each
check, instead of a frozen CB_STARTING_BANKROLL_USD. Run from the repo root in
the venv (no pytest):
    python3 scripts/test_cb_adaptive.py
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Deterministic env: clear any CB_* overrides the shell might carry.
for _k in ("CB_DAILY_LOSS_PCT", "CB_ROLLING_LOSS_PCT", "CB_DAILY_EXPOSURE_PCT",
           "CB_ROLLING_EXPOSURE_PCT", "CB_STARTING_BANKROLL_USD"):
    os.environ.pop(_k, None)

from src.risk.circuit_breaker import CircuitBreaker, CircuitBreakerConfig

fails = []


def check(name, cond):
    print(f"  [{'ok ' if cond else 'FAIL'}] {name}")
    if not cond:
        fails.append(name)


class FakeSettlements:
    """Stand-in for SettlementsStore: returns a fixed realized PnL (cents)."""
    def __init__(self, cents=0):
        self.cents = cents

    def realized_pnl_cents(self, since_iso, strategy_name):
        return self.cents


def tmp_db():
    return Path(tempfile.mkdtemp()) / "cb_test.sqlite"


# --- _effective_bankroll: provider wins when valid, else static fallback ---
cb = CircuitBreaker(
    CircuitBreakerConfig(starting_bankroll_usd=100.0, paper_trade_db=tmp_db()),
    settlements_store=FakeSettlements(),
)
check("no provider -> static base $100", cb._effective_bankroll() == 100.0)
cb.set_bankroll_provider(lambda: 250.0)
check("provider -> live balance $250", cb._effective_bankroll() == 250.0)
cb.set_bankroll_provider(lambda: None)
check("provider None -> fallback $100", cb._effective_bankroll() == 100.0)
cb.set_bankroll_provider(lambda: 0.0)
check("provider 0 -> fallback $100", cb._effective_bankroll() == 100.0)
cb.set_bankroll_provider(lambda: -5.0)
check("provider negative -> fallback $100", cb._effective_bankroll() == 100.0)


def _boom():
    raise RuntimeError("balance probe down")


cb.set_bankroll_provider(_boom)
check("provider raises -> fallback $100 (no crash)", cb._effective_bankroll() == 100.0)

# --- Tier 5 (daily loss) threshold scales with the LIVE balance ---
# daily_loss_pct=0.10; a fixed $15 realized loss. Same loss, different balance:
cb5 = CircuitBreaker(
    CircuitBreakerConfig(starting_bankroll_usd=100.0, daily_loss_pct=0.10, paper_trade_db=tmp_db()),
    settlements_store=FakeSettlements(-1500),
)
check("Tier5 HALTS at base $100 (thr $10 < loss $15)", cb5._tier5_check().is_halt)
cb5.set_bankroll_provider(lambda: 200.0)
check("Tier5 ALLOWS at live $200 (thr $20 > loss $15)", not cb5._tier5_check().is_halt)
cb5.set_bankroll_provider(lambda: 120.0)
check("Tier5 HALTS again at live $120 (thr $12 < loss $15)", cb5._tier5_check().is_halt)

# --- Tier 6 (rolling loss) threshold scales with the LIVE balance ---
cb6 = CircuitBreaker(
    CircuitBreakerConfig(starting_bankroll_usd=100.0, rolling_loss_pct=0.10, paper_trade_db=tmp_db()),
    settlements_store=FakeSettlements(-1500),
)
check("Tier6 HALTS at base $100 (thr $10 < loss $15)", cb6._tier6_check().is_halt)
cb6.set_bankroll_provider(lambda: 300.0)
check("Tier6 ALLOWS at live $300 (thr $30 > loss $15)", not cb6._tier6_check().is_halt)

# --- exposure pct stored from env so Tier 2/3 can recompute live too ---
os.environ["CB_DAILY_EXPOSURE_PCT"] = "5.0"
os.environ["CB_ROLLING_EXPOSURE_PCT"] = "30.0"
cfg = CircuitBreakerConfig(starting_bankroll_usd=100.0, paper_trade_db=tmp_db())
check("daily_exposure_pct stored from env (=5.0)", cfg.daily_exposure_pct == 5.0)
check("rolling_exposure_pct stored from env (=30.0)", cfg.rolling_exposure_pct == 30.0)
check("daily exposure absolute still computed ($500)", cfg.daily_exposure_threshold_usd == 500.0)
os.environ.pop("CB_DAILY_EXPOSURE_PCT", None)
os.environ.pop("CB_ROLLING_EXPOSURE_PCT", None)

# --- adaptive per-market position cap (LIVE_MAX_POSITION_PCT) ---
from src.strategies.v12_model import _adaptive_position_cap_usd

check("cap: 4% of $250 balance = $10", _adaptive_position_cap_usd(0.04, lambda: 250.0, 10.0) == 10.0)
check("cap: scales up - 4% of $500 = $20", _adaptive_position_cap_usd(0.04, lambda: 500.0, 10.0) == 20.0)
check("cap: scales down - 4% of $125 = $5", _adaptive_position_cap_usd(0.04, lambda: 125.0, 10.0) == 5.0)
check("cap: no pct -> fallback $10", _adaptive_position_cap_usd(None, lambda: 250.0, 10.0) == 10.0)
check("cap: no provider -> fallback $10", _adaptive_position_cap_usd(0.04, None, 10.0) == 10.0)
check("cap: provider None -> fallback $10", _adaptive_position_cap_usd(0.04, lambda: None, 10.0) == 10.0)
check("cap: provider error -> fallback $10", _adaptive_position_cap_usd(0.04, _boom, 10.0) == 10.0)

print()
if fails:
    print(f"{len(fails)} FAILURE(S): " + "; ".join(fails))
    sys.exit(1)
print("ALL CHECKS PASSED")
sys.exit(0)
