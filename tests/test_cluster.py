"""Tests for cluster-aware inference.

The key test builds data where the same patients dominate the discordant pairs:
the image-level McNemar test is significant, and the cluster-aware test must not
be. If that holds, the correction is doing what it claims.
"""

import numpy as np
import pytest
from scipy import stats

from pneumonia_stats.cluster import cluster_bootstrap, mcnemar_cluster
from pneumonia_stats.core import paired_bootstrap


def _make_clustered_case():
    """20 patients x 10 images, with discordance concentrated inside patients."""
    groups = np.repeat([f"p{i}" for i in range(20)], 10)
    correct_a = np.zeros(200, dtype=bool)
    correct_b = np.zeros(200, dtype=bool)

    # 10 patients: model A always wrong, model B always right (10 each).
    correct_b[:100] = True
    # 10 patients: model B wrong on 5 of 10 images, A always right.
    correct_a[100:] = True
    for patient in range(10):
        start = 100 + patient * 10
        correct_b[start:start + 5] = True
    return groups, correct_a, correct_b


def test_mcnemar_cluster_reveals_effective_sample_size():
    groups, correct_a, correct_b = _make_clustered_case()
    result = mcnemar_cluster(correct_a, correct_b, groups)

    assert result["n01_baseline_wrong_challenger_right"] == 100
    assert result["n10_baseline_right_challenger_wrong"] == 50
    assert result["n_images"] == 200
    assert result["n_clusters"] == 20

    # Naive test is significant; the clustered one must not be.
    assert result["p_iid"] < 0.001
    assert result["p_value"] > 0.05
    assert result["design_effect"] > 1.0
    assert result["conclusion_changed"] is True


def test_mcnemar_cluster_matches_iid_when_each_image_is_its_own_patient():
    rng = np.random.default_rng(0)
    n = 400
    correct_a = rng.random(n) < 0.85
    correct_b = rng.random(n) < 0.90
    groups = np.arange(n)

    result = mcnemar_cluster(correct_a, correct_b, groups)
    n01 = int(np.sum(~correct_a & correct_b))
    n10 = int(np.sum(correct_a & ~correct_b))
    chi2 = max((abs(n01 - n10) - 1.0) ** 2 / (n01 + n10), 0.0)
    edwards_p = stats.chi2.sf(chi2, df=1)

    assert result["design_effect"] == pytest.approx(1.0, abs=0.05)
    assert result["p_value"] == pytest.approx(edwards_p, abs=0.02)


def test_mcnemar_cluster_requires_two_clusters():
    with pytest.raises(ValueError, match="at least two groups"):
        mcnemar_cluster([True, False], [True, True], ["p1", "p1"])


def test_mcnemar_cluster_rejects_length_mismatch():
    with pytest.raises(ValueError, match="equal length"):
        mcnemar_cluster([True], [True, False], ["p1", "p2"])


def test_cluster_bootstrap_point_estimate_matches_observed_difference():
    y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0] * 5)
    pred_a = np.array([0, 0, 0, 1, 0, 1, 0, 0] * 5)
    pred_b = np.array([0, 0, 1, 1, 0, 1, 1, 0] * 5)
    groups = np.repeat([f"p{i}" for i in range(10)], 4)

    result = cluster_bootstrap(
        y_true, pred_a, pred_b, groups, "accuracy", n_resamples=500
    )
    expected = np.mean(pred_b == y_true) - np.mean(pred_a == y_true)
    assert result["point_estimate"] == pytest.approx(expected)
    assert result["n_clusters"] == 10
    assert result["n_images"] == 40
    assert result["ci_low"] <= result["point_estimate"] <= result["ci_high"]


def test_cluster_bootstrap_is_deterministic_for_a_seed():
    rng = np.random.default_rng(1)
    n = 120
    y_true = rng.integers(0, 2, n)
    pred_a = rng.integers(0, 2, n)
    pred_b = rng.integers(0, 2, n)
    groups = rng.integers(0, 20, n)

    first = cluster_bootstrap(y_true, pred_a, pred_b, groups, "accuracy", 300, seed=9)
    second = cluster_bootstrap(y_true, pred_a, pred_b, groups, "accuracy", 300, seed=9)
    assert first == second


def test_cluster_bootstrap_singletons_resemble_image_level_bootstrap():
    rng = np.random.default_rng(2)
    n = 200
    y_true = rng.integers(0, 2, n)
    pred_a = rng.integers(0, 2, n)
    pred_b = np.where(rng.random(n) < 0.9, y_true, 1 - y_true)
    groups = np.arange(n)

    clustered = cluster_bootstrap(y_true, pred_a, pred_b, groups, "accuracy", 2000, seed=3)
    image_level = paired_bootstrap(y_true, pred_a, pred_b, "accuracy", 2000, seed=3)

    assert clustered["point_estimate"] == pytest.approx(image_level["point_estimate"])
    assert clustered["ci_low"] == pytest.approx(image_level["ci_low"], abs=0.03)
    assert clustered["ci_high"] == pytest.approx(image_level["ci_high"], abs=0.03)


def test_cluster_bootstrap_requires_two_clusters():
    with pytest.raises(ValueError, match="at least two groups"):
        cluster_bootstrap([0, 1], [0, 1], [0, 1], ["p1", "p1"])


def test_cluster_bootstrap_rejects_bad_metric():
    with pytest.raises(ValueError, match="metric must be"):
        cluster_bootstrap([0, 1], [0, 1], [0, 1], ["a", "b"], metric="f1")
