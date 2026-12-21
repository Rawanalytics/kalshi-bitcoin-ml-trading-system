"""Strategy performance statistics - readers for the sqlite trade log.

Computes the metrics AFML Ch.14 cares about:
    - Hit rate (% of fully-realized trades that won)
    - Sharpe ratio (annualized)
    - Probabilistic Sharpe Ratio (PSR vs benchmark of 0)
    - Deflated Sharpe Ratio (DSR - penalizes for multiple-trial overfitting)
    - Max drawdown
    - Total fees paid
    - Realized vs unrealized PnL split

Inputs:
    - sqlite trade log produced by src.paper_trade.trade_log
    - settlement events (provided externally - Kalshi settlement detection
      is not yet integrated; for now we accept a table of settlements as input)

Outputs: a dataclass with the above metrics, plus a `to_dict()` helper.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class StrategyStats:
    strategy: str
    n_fills: int
    n_trades: int                # complete round-trips (entry + settlement)
    total_contracts: int
    total_fees_cents: int
    realized_pnl_cents: int
    hit_rate: float | None       # None when n_trades == 0
    sharpe: float | None
    psr: float | None
    deflated_sharpe: float | None
    max_drawdown_cents: int
    n_trials: int                # number of distinct strategies / hyperparam combos
                                 # (used to deflate the Sharpe)

    def to_dict(self) -> dict:
        return asdict(self)


def load_fills(db_path: Path, *, strategy: str | None = None) -> pd.DataFrame:
    """Load fills from sqlite into a DataFrame, optionally filtered by strategy."""
    import sqlite3

    if not db_path.exists():
        return pd.DataFrame(
            columns=["id", "ts", "market_ticker", "side", "action", "contracts",
                     "price_cents", "fee_cents", "is_maker", "reason", "strategy"]
        )

    conn = sqlite3.connect(str(db_path))
    try:
        if strategy:
            df = pd.read_sql_query(
                "SELECT * FROM fills WHERE strategy = ? ORDER BY ts ASC",
                conn,
                params=(strategy,),
            )
        else:
            df = pd.read_sql_query("SELECT * FROM fills ORDER BY ts ASC", conn)
    finally:
        conn.close()
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def compute_per_fill_pnl(fills: pd.DataFrame, settlements: pd.DataFrame) -> pd.DataFrame:
    """Match fills to market settlements and compute realized PnL per fill.

    settlements: DataFrame with columns ['market_ticker', 'settled_yes' (bool)].
    Each row tells us how a market resolved.

    Returns the fills DataFrame with extra columns:
        settled (bool), settled_yes (bool|NaN), realized_pnl_cents (int|NaN).
    For markets we haven't seen settle, realized_pnl_cents is NaN (open trade).
    """
    if fills.empty:
        return fills.assign(settled=False, settled_yes=np.nan, realized_pnl_cents=np.nan)

    sett = settlements.set_index("market_ticker")["settled_yes"].to_dict()
    out = fills.copy()
    out["settled"] = out["market_ticker"].map(lambda t: t in sett)
    out["settled_yes"] = out["market_ticker"].map(sett)

    def per_row_pnl(row: pd.Series) -> float:
        if not row["settled"]:
            return np.nan
        # Each contract pays $1 if the held side wins.
        win = (row["side"] == "yes" and row["settled_yes"]) or \
              (row["side"] == "no"  and not row["settled_yes"])
        if row["action"] == "buy":
            payoff_per = 100 if win else 0
            gross = (payoff_per - row["price_cents"]) * row["contracts"]
        else:
            # Selling realizes price - 0 (if we're short and the trade is closed
            # by us selling); this rarely applies for our paper-trading flow.
            gross = row["price_cents"] * row["contracts"]
        return gross - row["fee_cents"]

    out["realized_pnl_cents"] = out.apply(per_row_pnl, axis=1)
    return out


def compute_stats(
    fills: pd.DataFrame,
    settlements: pd.DataFrame,
    *,
    strategy: str = "unknown",
    n_trials: int = 1,
) -> StrategyStats:
    """Top-level stats computation given fills + market settlements."""
    if fills.empty:
        return StrategyStats(
            strategy=strategy, n_fills=0, n_trades=0, total_contracts=0,
            total_fees_cents=0, realized_pnl_cents=0, hit_rate=None,
            sharpe=None, psr=None, deflated_sharpe=None,
            max_drawdown_cents=0, n_trials=n_trials,
        )

    augmented = compute_per_fill_pnl(fills, settlements)
    closed = augmented[augmented["settled"] & augmented["realized_pnl_cents"].notna()]

    n_fills = len(fills)
    total_contracts = int(fills["contracts"].sum())
    total_fees = int(fills["fee_cents"].sum())
    realized = int(closed["realized_pnl_cents"].sum()) if not closed.empty else 0

    if closed.empty:
        return StrategyStats(
            strategy=strategy, n_fills=n_fills, n_trades=0,
            total_contracts=total_contracts, total_fees_cents=total_fees,
            realized_pnl_cents=realized, hit_rate=None,
            sharpe=None, psr=None, deflated_sharpe=None,
            max_drawdown_cents=0, n_trials=n_trials,
        )

    hit_rate = float((closed["realized_pnl_cents"] > 0).mean())
    pnl_series = closed["realized_pnl_cents"].astype(float)
    sharpe = _annualized_sharpe(pnl_series, closed["ts"])
    psr = _probabilistic_sharpe(pnl_series, sr_benchmark=0.0)
    deflated = _deflated_sharpe(pnl_series, n_trials=n_trials)
    cumulative = pnl_series.cumsum()
    drawdown = int((cumulative - cumulative.cummax()).min())

    return StrategyStats(
        strategy=strategy,
        n_fills=n_fills,
        n_trades=int(len(closed)),
        total_contracts=total_contracts,
        total_fees_cents=total_fees,
        realized_pnl_cents=realized,
        hit_rate=hit_rate,
        sharpe=sharpe,
        psr=psr,
        deflated_sharpe=deflated,
        max_drawdown_cents=drawdown,
        n_trials=n_trials,
    )


# --- internals --------------------------------------------------------------


def _annualized_sharpe(pnl_cents: pd.Series, ts: pd.Series) -> float | None:
    if len(pnl_cents) < 2:
        return None
    mu = float(pnl_cents.mean())
    sd = float(pnl_cents.std(ddof=1))
    if sd == 0 or math.isnan(sd):
        return None
    # Estimate trades-per-year from the empirical density.
    span_days = max(1.0, (ts.max() - ts.min()).total_seconds() / 86400.0)
    trades_per_year = 365.0 * len(pnl_cents) / span_days
    return mu / sd * math.sqrt(trades_per_year)


def _probabilistic_sharpe(pnl_cents: pd.Series, *, sr_benchmark: float) -> float | None:
    """Bailey & Lopez de Prado (2012). P(true_SR > benchmark | observed SR)."""
    n = len(pnl_cents)
    if n < 4:
        return None
    sr = float(pnl_cents.mean() / pnl_cents.std(ddof=1))
    if math.isnan(sr):
        return None
    skew = float(stats.skew(pnl_cents, bias=False))
    kurt = float(stats.kurtosis(pnl_cents, fisher=True, bias=False))
    denom = math.sqrt((1 - skew * sr + (kurt / 4) * sr * sr) / (n - 1))
    if denom == 0:
        return None
    z = (sr - sr_benchmark) / denom
    return float(stats.norm.cdf(z))


def _deflated_sharpe(pnl_cents: pd.Series, *, n_trials: int) -> float | None:
    """López de Prado's Deflated Sharpe (2014).
    Penalizes the observed Sharpe for the number of strategies effectively tested.
    """
    n = len(pnl_cents)
    if n < 4 or n_trials < 1:
        return None
    sr = float(pnl_cents.mean() / pnl_cents.std(ddof=1))
    if math.isnan(sr):
        return None
    # Expected max Sharpe under the null hypothesis with n_trials independent trials.
    e_max = (
        (1 - np.euler_gamma) * stats.norm.ppf(1 - 1.0 / n_trials)
        + np.euler_gamma * stats.norm.ppf(1 - 1.0 / (n_trials * math.e))
    )
    skew = float(stats.skew(pnl_cents, bias=False))
    kurt = float(stats.kurtosis(pnl_cents, fisher=True, bias=False))
    denom = math.sqrt((1 - skew * sr + (kurt / 4) * sr * sr) / (n - 1))
    if denom == 0:
        return None
    z = (sr - e_max) / denom
    return float(stats.norm.cdf(z))
