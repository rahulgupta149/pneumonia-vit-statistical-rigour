"""Power and sample-size planning for McNemar's paired test.

A paired comparison of two classifiers only has power through its *discordant*
pairs: images the two models classify differently. This module answers the two
questions that matter when planning a study:

* How many discordant pairs are needed to detect a given effect?
* Given an expected discordance rate, how many test images does that imply?

The calculation uses the exact conditional (binomial) McNemar test rather than a
normal approximation, so it is valid for the small discordant counts that are
common in medical imaging comparisons.

Effect size is expressed as the conditional odds ratio ``OR = n01 / n10``.
``OR = 2`` means that, among images where the models disagree, the challenger is
twice as likely as the baseline to be the correct one.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from .core import DEFAULT_ALPHA

__all__ = [
    "minimum_detectable_odds_ratio",
    "mcnemar_power",
    "plan",
    "required_discordant_pairs",
    "required_images",
]

MAX_PAIRS = 20_000

# The exact two-sided test can only reject at alpha = 0.05 once at least six
# discordant pairs are observed: 2 * 0.5**5 = 0.0625 exceeds 0.05.
MIN_FEASIBLE_PAIRS = 6


def _rejection_mask(n_discordant: int, alpha: float) -> np.ndarray:
    """Which discordant counts reject H0 under the two-sided exact test.

    Uses the same convention as ``scipy.stats.binomtest``: the two-sided
    p-value is ``2 * min(P(X <= k), P(X >= k))``, capped at 1. Computing the
    rejection set directly avoids small disagreements between a critical-value
    approximation and the test actually reported in the paper.
    """
    k = np.arange(n_discordant + 1)
    pmf = stats.binom.pmf(k, n_discordant, 0.5)
    cdf = np.cumsum(pmf)                    # P(X <= k)
    survivor = np.cumsum(pmf[::-1])[::-1]   # P(X >= k)
    two_sided = np.minimum(1.0, 2.0 * np.minimum(cdf, survivor))
    return two_sided <= alpha


def mcnemar_power(
    n_discordant: int, odds_ratio: float, alpha: float = DEFAULT_ALPHA
) -> float:
    """Exact power of the two-sided McNemar test.

    Parameters
    ----------
    n_discordant
        Number of discordant pairs that will be observed.
    odds_ratio
        Conditional odds ratio ``n01 / n10`` under the alternative.
    alpha
        Two-sided significance level.

    Returns
    -------
    float
        Probability of rejecting the null.
    """
    if n_discordant < 1:
        raise ValueError("n_discordant must be at least 1")
    if odds_ratio <= 0:
        raise ValueError("odds_ratio must be positive")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    share = odds_ratio / (1.0 + odds_ratio)      # P(pair favours challenger)
    k = np.arange(n_discordant + 1)
    reject = _rejection_mask(n_discordant, alpha)
    return float(stats.binom.pmf(k, n_discordant, share)[reject].sum())


def _normal_approximation(odds_ratio: float, alpha: float, power: float) -> float:
    """Normal-approximation sample size, used only to start the search."""
    share = odds_ratio / (1.0 + odds_ratio)
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_power = stats.norm.ppf(power)
    return 0.25 * (z_alpha + z_power) ** 2 / (share - 0.5) ** 2


def required_discordant_pairs(
    odds_ratio: float,
    alpha: float = DEFAULT_ALPHA,
    power: float = 0.80,
    max_pairs: int = MAX_PAIRS,
) -> int:
    """Smallest number of discordant pairs reaching the target power.

    Raises
    ------
    ValueError
        If ``odds_ratio <= 1`` (no effect to detect) or the target is not
        reached within ``max_pairs``.
    """
    if not 0 < power < 1:
        raise ValueError("power must be between 0 and 1")
    if odds_ratio <= 1.0:
        raise ValueError(
            "odds_ratio must exceed 1; orient the comparison so the challenger "
            "is the favoured model"
        )

    # Start below the normal approximation, then verify minimality.
    start = max(1, int(0.5 * _normal_approximation(odds_ratio, alpha, power)))
    if mcnemar_power(start, odds_ratio, alpha) >= power:
        start = 1

    for n_discordant in range(start, max_pairs + 1):
        if mcnemar_power(n_discordant, odds_ratio, alpha) >= power:
            return n_discordant
    raise ValueError(
        f"no solution within {max_pairs} discordant pairs; the effect "
        f"(OR = {odds_ratio}) is too small for a practical study"
    )


def required_images(n_discordant: int, discordance_rate: float) -> int:
    """Test-set size implied by a discordance rate (discordant pairs / images)."""
    if n_discordant < 1:
        raise ValueError("n_discordant must be at least 1")
    if not 0 < discordance_rate <= 1:
        raise ValueError("discordance_rate must be in (0, 1]")
    return int(math.ceil(n_discordant / discordance_rate))


def minimum_detectable_odds_ratio(
    n_discordant: int,
    alpha: float = DEFAULT_ALPHA,
    power: float = 0.80,
    max_odds_ratio: float = 1e6,
) -> float:
    """Smallest conditional odds ratio detectable with ``n_discordant`` pairs.

    This is the *minimum detectable effect*: the weakest effect (in the
    favourable direction) that the planned test would reject with probability
    ``power``. It is the honest alternative to post-hoc power, which only
    restates the observed p-value.

    Power increases monotonically with the odds ratio, so a geometric bisection
    finds the smallest OR whose exact power reaches ``power``.

    Raises
    ------
    ValueError
        If fewer than :data:`MIN_FEASIBLE_PAIRS` discordant pairs are available,
        because the exact test cannot reject at alpha = 0.05 at any effect size.
    """
    if not 0 < power < 1:
        raise ValueError("power must be between 0 and 1")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if n_discordant < MIN_FEASIBLE_PAIRS:
        raise ValueError(
            f"the exact two-sided test cannot reach alpha = {alpha} with "
            f"{n_discordant} discordant pair(s); at least "
            f"{MIN_FEASIBLE_PAIRS} are required"
        )
    if mcnemar_power(n_discordant, max_odds_ratio, alpha) < power:
        raise ValueError(
            f"power stays below {power} even at OR = {max_odds_ratio:g}; "
            "increase the number of discordant pairs"
        )

    low, high = 1.0 + 1e-12, float(max_odds_ratio)
    for _ in range(200):
        middle = math.sqrt(low * high)          # geometric midpoint
        if mcnemar_power(n_discordant, middle, alpha) >= power:
            high = middle
        else:
            low = middle
        if high / low < 1.0 + 1e-9:
            break
    return float(high)


def plan(
    odds_ratio: float,
    discordance_rate: float,
    alpha: float = DEFAULT_ALPHA,
    power: float = 0.80,
) -> dict:
    """Full planning result for one effect size and discordance rate."""
    n_pairs = required_discordant_pairs(odds_ratio, alpha, power)
    n_images = required_images(n_pairs, discordance_rate)
    return {
        "odds_ratio": float(odds_ratio),
        "alpha": float(alpha),
        "target_power": float(power),
        "required_discordant_pairs": int(n_pairs),
        "discordance_rate": float(discordance_rate),
        "required_test_images": int(n_images),
        "achieved_power": float(mcnemar_power(n_pairs, odds_ratio, alpha)),
    }
