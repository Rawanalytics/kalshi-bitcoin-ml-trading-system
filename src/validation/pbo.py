"""Probability of Backtest Overfitting (PBO) - AFML Ch11.

When you sweep N strategy variants and report the best, the apparent best is
biased upward. PBO quantifies how likely the apparent best is overfit (i.e.,
random) rather than real edge.

Algorithm (Combinatorially Symmetric Cross-Validation):
    1. Split observations into S equal-size groups (here = our k folds x buffers x tb-configs)
    2. For each combination of S/2 groups (the "in-sample"):
        a. Find the strategy with best in-sample performance
        b. Check that same strategy's out-of-sample rank in the remaining S/2 groups
        c. Compute logit of that rank
    3. PBO = fraction of combinations where logit < 0 (i.e., out-of-sample rank
       is below median, meaning the in-sample best looked worse than median OOS)

Higher PBO = more overfit. PBO around 50% means random; PBO > 50% means
selecting the best in-sample is actually counter-productive (overfit) on
out-of-sample data.

Reference: AFML Ch11, Lopez de Prado.
"""

from __future__ import annotations

import itertools

import numpy as np


def probability_of_backtest_overfitting(
    pnl_matrix: np.ndarray,
    n_partitions: int = 16,
) -> dict:
    """Compute PBO for a matrix of strategy returns.

    Args:
        pnl_matrix: shape (T, N) where T = time periods, N = strategies tested
        n_partitions: number of equal-size groups to split observations into.
            Must be even. Higher = more granular but slower (binom growth).

    Returns:
        dict with:
          pbo: probability the in-sample best is OOS-overfit (0 to 1; >0.5 = bad)
          stochastic_dominance: fraction of strategies where IS strictly dominates OOS
          logit_distribution: array of logit ranks (one per partition pair)
    """
    if n_partitions % 2 != 0:
        raise ValueError("n_partitions must be even")

    T, N = pnl_matrix.shape
    if T < n_partitions or N < 2:
        return {"pbo": float("nan"), "stochastic_dominance": float("nan"),
                "logit_distribution": np.array([])}

    # Split rows into n_partitions equal groups (drop remainder)
    rows_per_partition = T // n_partitions
    if rows_per_partition < 1:
        return {"pbo": float("nan"), "stochastic_dominance": float("nan"),
                "logit_distribution": np.array([])}

    partitions = [
        pnl_matrix[i * rows_per_partition:(i + 1) * rows_per_partition]
        for i in range(n_partitions)
    ]

    # All combinations of n_partitions/2 groups (in-sample)
    is_indices_iter = list(itertools.combinations(range(n_partitions), n_partitions // 2))
    logits = []
    n_dominated = 0

    for is_idx in is_indices_iter:
        oos_idx = tuple(i for i in range(n_partitions) if i not in is_idx)
        in_sample = np.concatenate([partitions[i] for i in is_idx], axis=0)
        out_sample = np.concatenate([partitions[i] for i in oos_idx], axis=0)

        # Per-strategy mean (proxy for Sharpe - could use Sharpe directly)
        is_means = in_sample.mean(axis=0)
        oos_means = out_sample.mean(axis=0)

        # In-sample best strategy
        is_best_idx = int(np.argmax(is_means))

        # Out-of-sample rank of that strategy (0 = worst, N-1 = best)
        oos_rank = int(np.sum(oos_means <= oos_means[is_best_idx])) - 1
        # Normalize to [0, 1]
        rank_pct = (oos_rank + 1) / (N + 1)
        # Clip to avoid log(0) / log(inf)
        rank_pct = max(min(rank_pct, 1 - 1e-9), 1e-9)
        logit = float(np.log(rank_pct / (1 - rank_pct)))
        logits.append(logit)

        if oos_means[is_best_idx] < np.median(oos_means):
            n_dominated += 1

    logits_arr = np.array(logits)
    pbo = float((logits_arr < 0).mean())
    stochastic_dominance = n_dominated / len(is_indices_iter)
    return {
        "pbo": pbo,
        "stochastic_dominance": stochastic_dominance,
        "logit_distribution": logits_arr,
    }
