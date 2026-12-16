"""Bet sizing for Kalshi binary contracts (AFML Ch. 10, adapted).

Kalshi makes Kelly easy because contract prices ARE probabilities (in cents).
For a YES contract priced at p_market, paying out $1 if YES:

    expected payoff = p_model * (1 - p_market) - (1 - p_model) * p_market
                    = p_model - p_market

The Kelly fraction for this bet (of bankroll) is:

    f* = (p_model * b - (1 - p_model)) / b
    where b = (1 - p_market) / p_market    (decimal odds)

We multiply by `kelly_fraction` (0.1-0.25) for safety margin against:
    - calibration error in p_model
    - bid-ask spread / slippage
    - parameter drift
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BetDecision:
    """Output of the bet sizer."""

    side: str | None       # 'yes', 'no', or None (skip)
    fraction: float        # fraction of bankroll to risk; 0 if skip
    edge: float            # p_model - p_market (positive favors YES, negative favors NO)
    kelly: float           # raw Kelly, before fractional scaling

    @property
    def is_trade(self) -> bool:
        return self.side is not None and self.fraction > 0


def fractional_kelly(
    *,
    p_model: float,
    p_market_yes: float,
    kelly_fraction: float = 0.10,
    min_edge: float = 0.02,        # require >2 cents of edge
    min_fraction: float = 0.005,   # don't bother with bets <0.5% of bankroll
    max_fraction: float = 0.05,    # never put more than 5% of bankroll in one market
) -> BetDecision:
    """Compute the bet decision for a single Kalshi YES/NO market.

    :param p_model: model's predicted probability of YES outcome (0..1).
    :param p_market_yes: current Kalshi YES quote in dollars (0..1).
    :param kelly_fraction: scale factor on Kelly (0.10-0.25 typical).
    :param min_edge: skip if |p_model - p_market_yes| < min_edge.
    :param min_fraction: skip if computed |fraction| < min_fraction.
    :param max_fraction: cap absolute |fraction| at this.
    """
    p_model = max(min(p_model, 1 - 1e-6), 1e-6)
    p_market_yes = max(min(p_market_yes, 1 - 1e-6), 1e-6)

    edge = p_model - p_market_yes

    if abs(edge) < min_edge:
        return BetDecision(side=None, fraction=0.0, edge=edge, kelly=0.0)

    if edge > 0:
        # Buy YES at p_market_yes (so $p stake returns $1, payoff = (1-p)/p)
        b = (1 - p_market_yes) / p_market_yes
        kelly = (p_model * b - (1 - p_model)) / b
        side = "yes"
        p_for_market = p_market_yes
    else:
        # Buy NO at (1 - p_market_yes)
        p_no = 1 - p_market_yes
        p_model_no = 1 - p_model
        b = (1 - p_no) / p_no
        kelly = (p_model_no * b - (1 - p_model_no)) / b
        side = "no"
        p_for_market = p_no

    if kelly <= 0:
        return BetDecision(side=None, fraction=0.0, edge=edge, kelly=kelly)

    fraction = max(min(kelly_fraction * kelly, max_fraction), 0.0)

    if fraction < min_fraction:
        return BetDecision(side=None, fraction=0.0, edge=edge, kelly=kelly)

    return BetDecision(side=side, fraction=fraction, edge=edge, kelly=kelly)


def contracts_from_fraction(
    bankroll_usd: float, fraction: float, contract_price_cents: int
) -> int:
    """Translate (fraction-of-bankroll, contract_price) into integer contract count.

    Each contract risks contract_price_cents cents (or (100 - contract_price_cents)
    if NO, but we pass the appropriate price for the chosen side).
    """
    if contract_price_cents <= 0 or contract_price_cents >= 100:
        return 0
    risk_per_contract = contract_price_cents / 100.0  # USD
    target_risk = bankroll_usd * fraction
    return max(int(target_risk // risk_per_contract), 0)
