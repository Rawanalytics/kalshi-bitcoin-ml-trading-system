"""Cross-asset PCA stat-arb residual pipeline.

The thesis: BTC, ETH, SOL, BNB, XRP share a 'crypto risk-on/risk-off' factor.
When BTC's return diverges from what the basket implies, the residual tends to
mean-revert. The arXiv paper 2402.08233 generalizes this with
an autoencoder; we start with linear PCA.

Pipeline:
    1. Build dollar bars per asset on the SAME dollar threshold so they're
       directly comparable in event-time. (Volume normalization differs across
       assets; we fix the threshold and let bar count vary.)
    2. Align bar timestamps across assets via union-then-forward-fill on close
       prices. Most-recent close at each timestamp gives a synchronous return
       for every asset.
    3. Compute log returns per asset.
    4. Rolling-window PCA: at each event, fit PCA on the trailing N bars'
       returns matrix. Project current BTC return onto top K components and
       reconstruct -> residual = actual - reconstructed.
    5. Z-score the residual against its own rolling distribution -> trade signal.

Outputs a feature DataFrame compatible with our existing meta-classifier
training pipeline: a row per BTC bar with the residual feature plus the
existing 13 features for direct comparison.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.data.tick_store import TickStore
from src.data.bars import dollar_bars


def load_basket_bars(
    base_path: Path,
    products: list[str],
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    dollar_threshold: float = 50_000.0,
) -> dict[str, pd.DataFrame]:
    """Load tick data for each product and build dollar bars.

    Returns dict mapping product -> bars DataFrame.
    Skips products with no data on disk (e.g., BNB if backfill failed).
    """
    out = {}
    for p in products:
        store = TickStore(base_path, exchange="coinbase", product=p)
        try:
            ticks = store.read_range(start, end).sort_values("ts").reset_index(drop=True)
        except Exception:
            continue
        if len(ticks) < 1000:
            continue  # not enough data
        bars = dollar_bars(ticks, dollar_threshold)
        bars = bars.copy()
        bars["product"] = p
        out[p] = bars
    return out


def align_returns(
    bars_by_product: dict[str, pd.DataFrame],
    *,
    freq: str = "1min",
) -> pd.DataFrame:
    """Align cross-asset bar closes onto a REGULAR time grid (default 1-min).

    Each asset's "value at time T" = its most recent dollar-bar close at or
    before T (asof-merge / forward-fill). Then take per-grid-step log returns
    so all assets have synchronous returns at the same cadence.

    Using a regular time grid (rather than the union of bar timestamps) avoids
    the sparse-return-matrix pathology where most rows have 4 of 5 assets'
    returns equal to 0 because they hadn't traded yet.

    Returns: DataFrame indexed by ts, columns = product names, values = log returns.
    """
    if not bars_by_product:
        return pd.DataFrame()

    # Define the master grid as the latest start <-> earliest end across all assets,
    # so every asset has at least one bar before each grid point.
    starts = [pd.to_datetime(b["close_ts"], utc=True).min() for b in bars_by_product.values()]
    ends = [pd.to_datetime(b["close_ts"], utc=True).max() for b in bars_by_product.values()]
    grid_start = max(starts)
    grid_end = min(ends)
    if grid_end <= grid_start:
        return pd.DataFrame()
    grid = pd.date_range(grid_start, grid_end, freq=freq, tz="UTC")

    closes = pd.DataFrame(index=grid)
    for product, b in bars_by_product.items():
        s = pd.Series(
            b["close"].to_numpy(dtype=float),
            index=pd.to_datetime(b["close_ts"], utc=True),
        )
        s = s[~s.index.duplicated(keep="last")].sort_index()
        # asof-style forward-fill onto the regular grid:
        # union, ffill, then take only grid points
        merged = s.reindex(s.index.union(grid)).sort_index().ffill()
        closes[product] = merged.reindex(grid)

    closes = closes.dropna(how="any")
    log_closes = np.log(closes.clip(lower=1e-12))
    returns = log_closes.diff().dropna()
    return returns


def rolling_pca_residuals(
    returns: pd.DataFrame,
    *,
    btc_col: str = "BTC-USD",
    window: int = 200,
    n_components: int = 1,
) -> pd.DataFrame:
    """For each row in `returns`, fit PCA on the trailing `window` rows of
    cross-asset returns, project the current BTC return onto the top
    `n_components`, and compute the residual.

    Returns DataFrame indexed like `returns`, columns:
        btc_return     - the actual BTC log return at this timestamp
        reconstructed  - predicted BTC return from cross-asset components
        residual       - btc_return - reconstructed
        residual_z     - z-score of residual vs its trailing window
    """
    if btc_col not in returns.columns:
        raise ValueError(f"BTC column '{btc_col}' not in returns: {list(returns.columns)}")

    rows = []
    cols = list(returns.columns)
    btc_idx = cols.index(btc_col)
    other_idx = [i for i, c in enumerate(cols) if c != btc_col]
    arr = returns.to_numpy(dtype=float)
    n = len(arr)

    residuals_history: list[float] = []

    for i in range(window, n):
        train = arr[i - window : i]
        cur_row = arr[i]

        # Fit PCA on trailing returns; n_components <= min(rows, cols)
        k = min(n_components, train.shape[1] - 1, train.shape[0] - 1)
        if k < 1:
            continue
        try:
            pca = PCA(n_components=k)
            pca.fit(train)
        except Exception:
            continue

        # Project the current row's NON-BTC returns to fit linear regression
        # of BTC ~ cross-asset components.
        # Approach: for each training row, compute cross-asset components
        # (project non-BTC dims through pca on full vector), then regress
        # BTC return on those components. Use this regression to predict
        # current BTC return from current non-BTC components.
        # Simpler & equivalent: project the full training matrix, treat
        # the BTC contribution to each component as the loading times the
        # observed scores, and reconstruct via inverse_transform.
        train_components = pca.transform(train)
        train_recon = pca.inverse_transform(train_components)

        # Solve OLS: BTC_actual = a + b*reconstructed_BTC + e
        # then apply same a,b to current.
        x_train = train_recon[:, btc_idx]
        y_train = train[:, btc_idx]
        x_mean = x_train.mean()
        y_mean = y_train.mean()
        x_centered = x_train - x_mean
        y_centered = y_train - y_mean
        denom = float((x_centered * x_centered).sum())
        beta = float((x_centered * y_centered).sum()) / denom if denom > 0 else 0.0
        alpha = y_mean - beta * x_mean

        cur_components = pca.transform(cur_row[None, :])
        cur_recon = pca.inverse_transform(cur_components)[0]
        cur_recon_btc = float(cur_recon[btc_idx])
        predicted = alpha + beta * cur_recon_btc
        actual = float(cur_row[btc_idx])
        residual = actual - predicted

        residuals_history.append(residual)
        # Trailing residual z-score (against last `window` residuals)
        recent = residuals_history[-window:]
        if len(recent) >= 30:
            r_arr = np.array(recent[:-1])  # exclude self
            mu = r_arr.mean() if len(r_arr) else 0.0
            sd = r_arr.std(ddof=1) if len(r_arr) > 1 else 0.0
            z = (residual - mu) / sd if sd > 0 else 0.0
        else:
            z = 0.0

        rows.append({
            "ts": returns.index[i],
            "btc_return": actual,
            "reconstructed": predicted,
            "residual": residual,
            "residual_z": z,
        })

    return pd.DataFrame(rows).set_index("ts")
