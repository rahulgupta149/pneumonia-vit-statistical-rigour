"""Tests for the McNemar power and sample-size planner."""

import numpy as np
import pytest
from scipy import stats

from pneumonia_stats.power import (
    minimum_detectable_odds_ratio,
    mcnemar_power,
    plan,
    required_discordant_pairs,
    required_images,
)


def test_power_equals_the_size_of_the_exact_test_under_the_null():
    # With no effect, power is the actual size of the two-sided exact test,
    # which is slightly below alpha because the binomial is discrete.
    from pneumonia_stats.power import _rejection_mask

    for n in (30, 80, 200):
        k = np.arange(n + 1)
        size = float(stats.binom.pmf(k, n, 0.5)[_rejection_mask(n, 0.05)].sum())
        assert mcnemar_power(n, 1.0, 0.05) == pytest.approx(size)
        assert size <= 0.05
        assert size >= 0.02


def test_power_increases_with_sample_size():
    values = [mcnemar_power(n, 2.0, 0.05) for n in (10, 40, 80, 160)]
    assert all(later > earlier for earlier, later in zip(values, values[1:]))


def test_power_increases_with_effect_size():
    values = [mcnemar_power(60, odds, 0.05) for odds in (1.2, 1.5, 2.0, 3.0)]
    assert all(later > earlier for earlier, later in zip(values, values[1:]))


def test_power_matches_monte_carlo_simulation():
    n, odds, alpha = 70, 2.0, 0.05
    share = odds / (1.0 + odds)

    rng = np.random.default_rng(2024)
    trials, rejections = 20_000, 0
    for _ in range(trials):
        k = int(rng.binomial(n, share))
        if stats.binomtest(k, n, 0.5).pvalue < alpha:
            rejections += 1

    simulated = rejections / trials
    assert mcnemar_power(n, odds, alpha) == pytest.approx(simulated, abs=0.02)


def test_required_pairs_is_the_smallest_sufficient_n():
    n = required_discordant_pairs(2.0, 0.05, 0.80)
    assert mcnemar_power(n, 2.0, 0.05) >= 0.80
    assert mcnemar_power(n - 1, 2.0, 0.05) < 0.80


def test_required_pairs_order_sensible():
    easy = required_discordant_pairs(3.0, 0.05, 0.80)
    hard = required_discordant_pairs(1.5, 0.05, 0.80)
    assert 0 < easy < hard


def test_required_pairs_rejects_no_effect():
    with pytest.raises(ValueError, match="must exceed 1"):
        required_discordant_pairs(1.0)


def test_required_pairs_rejects_impractical_effect():
    with pytest.raises(ValueError, match="no solution"):
        required_discordant_pairs(1.01, 0.05, 0.80, max_pairs=500)


def test_required_images_rounds_up():
    assert required_images(90, 0.20) == 450
    assert required_images(91, 0.20) == 455


def test_required_images_validates_rate():
    with pytest.raises(ValueError, match="discordance_rate"):
        required_images(10, 0.0)


def test_plan_reports_consistent_numbers():
    result = plan(2.0, 0.15, 0.05, 0.80)
    assert result["required_test_images"] == int(
        np.ceil(result["required_discordant_pairs"] / 0.15)
    )
    assert result["achieved_power"] >= 0.80


def test_minimum_detectable_effect_reaches_target_power():
    n = 120
    mde = minimum_detectable_odds_ratio(n, 0.05, 0.80)
    assert mcnemar_power(n, mde, 0.05) >= 0.80
    assert mcnemar_power(n, mde * 0.95, 0.05) < 0.80


def test_minimum_detectable_effect_shrinks_with_more_pairs():
    values = [minimum_detectable_odds_ratio(n, 0.05, 0.80) for n in (30, 90, 300)]
    assert values[0] > values[1] > values[2]
    assert values[2] < 1.5


def test_minimum_detectable_effect_needs_a_feasible_test():
    # Two-sided exact McNemar cannot reject at 0.05 with five discordant pairs.
    with pytest.raises(ValueError, match="at least 6"):
        minimum_detectable_odds_ratio(5, 0.05, 0.80)


def test_minimum_detectable_effect_at_six_pairs_is_large():
    mde = minimum_detectable_odds_ratio(6, 0.05, 0.80)
    assert 10.0 < mde < 100.0
