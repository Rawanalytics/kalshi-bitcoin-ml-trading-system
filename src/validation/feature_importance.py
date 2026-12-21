"""Clustered Mean Decrease Accuracy (MDA) - AFML Ch8.

Tree-based feature importance from LightGBM/XGBoost biases toward features
with many splits, even when those features are highly correlated with others.
MDA via permutation gives a more reliable measure: for each feature (or cluster),
randomly shuffle its values across the test set and measure how much the
model's accuracy drops.

Clustered MDA goes one step further: instead of permuting individual features
(which underestimates importance for correlated features), we cluster
correlated features and permute the entire cluster together. This captures
their joint contribution rather than splitting credit.

Algorithm:
  1. Compute pairwise feature correlation matrix
  2. Convert correlation to distance: d = sqrt(0.5 x (1 - rho))
  3. Hierarchical clustering with distance threshold
  4. For each cluster: shuffle the cluster's features simultaneously, measure
     mean drop in log-loss across n_repeats permutations
  5. Normalize so importances sum to 1

Reference: AFML Ch8.3.2 (MDA), Lopez de Prado.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


def correlation_clusters(
    feature_matrix: np.ndarray,
    feature_names: list[str],
    *,
    distance_threshold: float = 0.5,
) -> dict[int, list[str]]:
    """Cluster features by correlation distance.

    Args:
        feature_matrix: shape (n_samples, n_features). NaN-safe via np.corrcoef.
        feature_names: column names matching feature_matrix
        distance_threshold: cut height in dendrogram. Smaller = more clusters.
            d = sqrt(0.5 x (1 - rho)); 0.5 means rho = 0.5 -> similar features.

    Returns:
        dict mapping cluster_id (1-indexed) to list of feature names in cluster.
    """
    n_features = feature_matrix.shape[1]
    if n_features < 2:
        return {1: feature_names}

    # Correlation matrix (NaN-safe; LightGBM may have NaNs in features)
    df = pd.DataFrame(feature_matrix, columns=feature_names)
    corr = df.corr().fillna(0.0).clip(-1.0, 1.0).to_numpy()

    # Distance matrix from correlation
    dist = np.sqrt(0.5 * (1 - corr))
    np.fill_diagonal(dist, 0.0)
    # Symmetric, so condense for linkage
    condensed = squareform(dist, checks=False)
    if not np.all(np.isfinite(condensed)):
        condensed = np.nan_to_num(condensed, nan=1.0)

    Z = linkage(condensed, method="average")
    cluster_ids = fcluster(Z, t=distance_threshold, criterion="distance")

    out: dict[int, list[str]] = {}
    for fname, cid in zip(feature_names, cluster_ids):
        out.setdefault(int(cid), []).append(fname)
    return out


def clustered_mda(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    *,
    distance_threshold: float = 0.5,
    n_repeats: int = 3,
    sample_weight: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> dict:
    """Clustered MDA feature importance.

    Args:
        model: trained classifier with predict_proba(X) returning (n, 2) probs
        X_test: test feature matrix
        y_test: test labels (0/1)
        feature_names: names matching X_test columns
        distance_threshold: clustering distance cutoff
        n_repeats: number of permutation repeats per cluster (avg drop)
        sample_weight: optional per-sample weights
        rng: random number generator (default: new with seed=42)

    Returns:
        dict with:
          clusters: list of (cluster_id, [feature_names], importance) tuples
                    sorted by importance descending
          baseline_logloss: model's log-loss before any permutation
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # Cluster features by correlation
    clusters = correlation_clusters(X_test, feature_names, distance_threshold=distance_threshold)

    # Map feature name -> column index
    name_to_idx = {name: i for i, name in enumerate(feature_names)}

    # Baseline log-loss
    def logloss(probs: np.ndarray, y: np.ndarray, w: np.ndarray | None) -> float:
        eps = 1e-12
        probs = np.clip(probs[:, 1], eps, 1 - eps)
        ll = -(y * np.log(probs) + (1 - y) * np.log(1 - probs))
        if w is None:
            return float(ll.mean())
        return float(np.average(ll, weights=w))

    baseline_probs = model.predict_proba(X_test)
    baseline_ll = logloss(baseline_probs, y_test, sample_weight)

    # Permute each cluster, measure drop
    n_samples = X_test.shape[0]
    cluster_importances = []
    for cluster_id, fnames in clusters.items():
        col_idxs = [name_to_idx[fn] for fn in fnames]

        drops = []
        for _ in range(n_repeats):
            X_perm = X_test.copy()
            perm = rng.permutation(n_samples)
            for c in col_idxs:
                X_perm[:, c] = X_test[perm, c]
            perm_probs = model.predict_proba(X_perm)
            perm_ll = logloss(perm_probs, y_test, sample_weight)
            drops.append(perm_ll - baseline_ll)
        importance = float(np.mean(drops))

        cluster_importances.append((cluster_id, fnames, importance))

    # Normalize by total
    total = sum(max(0.0, imp) for _, _, imp in cluster_importances)
    if total > 0:
        cluster_importances = [
            (cid, fnames, max(0.0, imp) / total)
            for cid, fnames, imp in cluster_importances
        ]
    cluster_importances.sort(key=lambda x: -x[2])

    return {
        "clusters": cluster_importances,
        "baseline_logloss": baseline_ll,
    }
