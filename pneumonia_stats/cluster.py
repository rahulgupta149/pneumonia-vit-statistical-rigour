"""Cluster-aware inference for paired classifiers.

Images from the same patient are not independent. When a test set contains
several images per patient, the effective sample size is the number of
*patients*, not the number of images, so image-level standard errors are too
small and p-values too optimistic.

This module provides the two corrections used in the notebook:

* :func:`cluster_bootstrap` — resample **patients** with replacement and
  recompute the paired metric difference, giving a CI that respects the
  clustering.
* :func:`mcnemar_cluster` — the McNemar difference in accuracy with a
  cluster-robust (sandwich) variance.

Both report the *design effect*: how much larger the cluster-aware standard
error is than the naive image-level one. A design effect of 1 means clustering
is irrelevant; 3 means the naive standard error is a third of the truth.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats

from .core import DEFAULT_ALPHA, DEFAULT_N_RESAMPLES, DEFAULT_SEED, auc_midrank

__all__ = [
    "cluster_bootstrap",
    "cluster_summary_table",
    "group_indices",
    "mcnemar_cluster",
]


def group_indices(groups: Sequence) -> list[np.ndarray]:
    """Map each distinct group to the array of row positions it occupies."""
    buckets: dict[object, list[int]] = {}
    for position, group in enumerate(groups):
        buckets.setdefault(group, []).append(position)
    return [np.asarray(positions, dtype=int) for positions in buckets.values()]


def _score(metric: str):
    if metric == "accuracy":
        return lambda truth, values: float(np.mean(truth == values))
    if metric == "auc":
        return auc_midrank
    raise ValueError("metric must be 'accuracy' or 'auc'")


def cluster_bootstrap(
    y_true: Sequence[int],
    values_a: Sequence[float],
    values_b: Sequence[float],
    groups: Sequence,
    metric: str = "accuracy",
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = DEFAULT_ALPHA,
) -> dict:
    """Percentile bootstrap for ``metric(B) - metric(A)`` resampling clusters.

    Whole patients are drawn with replacement, so every image of a patient
    stays together and the within-patient correlation is preserved.

    Parameters
    ----------
    y_true, values_a, values_b
        Equal-length per-image arrays. ``values_*`` are predicted labels for
        ``metric="accuracy"`` and P(PNEUMONIA) scores for ``metric="auc"``.
    groups
        Patient identifier for each image.

    Returns
    -------
    dict
        ``point_estimate`` (the observed difference), ``ci_low``/``ci_high``,
        an approximate two-sided bootstrap p-value, ``se``, the number of
        clusters, and the number of resamples that had to be skipped because
        they contained a single class.
    """
    y_true = np.asarray(y_true)
    a = np.asarray(values_a)
    b = np.asarray(values_b)
    groups = np.asarray(groups)

    n = len(y_true)
    if not (len(a) == len(b) == len(groups) == n):
        raise ValueError("y_true, values_a, values_b and groups must have equal length")
    if n < 2:
        raise ValueError("at least two observations are required")

    clusters = group_indices(groups)
    n_clusters = len(clusters)
    if n_clusters < 2:
        raise ValueError(
            f"clustering requires at least two groups, found {n_clusters}. "
            "Use the image-level bootstrap instead."
        )

    score = _score(metric)
    point = score(y_true, b) - score(y_true, a)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=float)
    valid = 0
    for _ in range(n_resamples):
        picked = rng.integers(0, n_clusters, size=n_clusters)
        index = np.concatenate([clusters[j] for j in picked])
        try:
            diffs[valid] = score(y_true[index], b[index]) - score(y_true[index], a[index])
        except ValueError:      # single-class resample: AUC undefined
            continue
        valid += 1

    if valid == 0:
        raise ValueError("every resample was degenerate; cannot build an interval")

    diffs = diffs[:valid]
    low, high = np.percentile(diffs, [100 * alpha / 2.0, 100 * (1 - alpha / 2.0)])
    p_two = min(1.0, 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0))))
    return {
        "metric": metric,
        "point_estimate": float(point),
        "ci_low": float(low),
        "ci_high": float(high),
        "se": float(np.std(diffs, ddof=1)) if valid > 1 else float("nan"),
        "p_value": float(p_two),
        "significant": bool(low > 0 or high < 0),
        "n_resamples": int(valid),
        "n_skipped": int(n_resamples - valid),
        "n_images": int(n),
        "n_clusters": int(n_clusters),
    }


def mcnemar_cluster(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
    groups: Sequence,
    alpha: float = DEFAULT_ALPHA,
) -> dict:
    """McNemar accuracy comparison with a cluster-robust variance.

    The estimand is the paired risk difference ``mean(correct_b) -
    mean(correct_a)``. Its variance is estimated from the per-cluster sums with
    the standard CR1 sandwich correction, which accounts for images of the same
    patient being correlated.

    The returned ``p_value`` is the cluster-aware Wald p-value; ``p_iid`` is the
    naive image-level McNemar p-value, shown for comparison. ``design_effect``
    is the ratio of the two variances: values well above 1 mean the naive test
    is anti-conservative.
    """
    correct_a = np.asarray(correct_a, dtype=bool)
    correct_b = np.asarray(correct_b, dtype=bool)
    groups = np.asarray(groups)

    if not (len(correct_a) == len(correct_b) == len(groups)):
        raise ValueError("correct_a, correct_b and groups must have equal length")

    n = len(correct_a)
    if n == 0:
        raise ValueError("no observations")

    delta = correct_b.astype(float) - correct_a.astype(float)
    clusters = group_indices(groups)
    n_clusters = len(clusters)
    if n_clusters < 2:
        raise ValueError(
            f"clustering requires at least two groups, found {n_clusters}"
        )

    difference = float(delta.mean())
    sums = np.array([delta[idx].sum() for idx in clusters])
    sizes = np.array([len(idx) for idx in clusters], dtype=float)

    # CR1: scale the cluster-sum residuals by G/(G-1).
    residuals = sums - sizes * difference
    variance = float((n_clusters / (n_clusters - 1.0)) * np.sum(residuals ** 2) / n ** 2)

    # Naive paired variance of the risk difference.
    n01 = int(np.sum(~correct_a & correct_b))
    n10 = int(np.sum(correct_a & ~correct_b))
    share01, share10 = n01 / n, n10 / n
    naive_variance = float((share01 + share10 - (share01 - share10) ** 2) / n)

    z_stat = difference / math.sqrt(variance) if variance > 0 else 0.0
    p_value = float(2.0 * stats.norm.sf(abs(z_stat)))

    chi2_naive = max((abs(n01 - n10) - 1.0) ** 2 / (n01 + n10), 0.0) if (n01 + n10) else 0.0
    p_iid = float(stats.chi2.sf(chi2_naive, df=1)) if (n01 + n10) else 1.0

    return {
        "risk_difference": difference,
        "variance_cluster": variance,
        "variance_iid": naive_variance,
        "design_effect": float(variance / naive_variance) if naive_variance > 0 else float("nan"),
        "z": float(z_stat),
        "p_value": p_value,
        "p_iid": p_iid,
        "n01_baseline_wrong_challenger_right": n01,
        "n10_baseline_right_challenger_wrong": n10,
        "discordant": n01 + n10,
        "n_images": int(n),
        "n_clusters": int(n_clusters),
        "significant": bool(p_value < alpha),
        "conclusion_changed": bool((p_iid < alpha) != (p_value < alpha)),
    }


def cluster_summary_table(groups: Sequence) -> dict:
    """Convenience wrapper: cluster counts and the implied design effect bound."""
    clusters = group_indices(groups)
    sizes = np.array([len(idx) for idx in clusters], dtype=float)
    n_images = int(sizes.sum())
    n_clusters = int(len(clusters))
    return {
        "n_images": n_images,
        "n_clusters": n_clusters,
        "mean_size": float(sizes.mean()) if n_clusters else 0.0,
        "max_size": int(sizes.max()) if n_clusters else 0,
        "max_naive_inflation": float(sizes.max()) if n_clusters else 1.0,
    }
