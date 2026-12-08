"""Tests for the CLAIM 2024 report generator."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from pneumonia_stats.claim import (
    CLAIM_ITEMS,
    build_claim_report,
    calibration_metrics,
    render_markdown,
    write_claim_report,
)


def _frame(n_normal=60, n_pneumonia=140):
    rng = np.random.default_rng(7)
    y_true = np.array([0] * n_normal + [1] * n_pneumonia)
    y_pred = y_true.copy()
    # Flip a fixed number to make the confusion matrix non-trivial.
    flip = rng.choice(len(y_true), size=15, replace=False)
    y_pred[flip] = 1 - y_pred[flip]
    prob = np.where(y_true == 1, 0.8, 0.2) + rng.normal(0, 0.1, len(y_true))
    prob = np.clip(prob, 0.01, 0.99)

    patients = [f"person{i % 50}" for i in range(len(y_true))]
    splits = ["train"] * 40 + ["test"] * (len(y_true) - 40)
    return pd.DataFrame({
        "image_path": [f"person{i % 50}_x_{i}.jpeg" for i in range(len(y_true))],
        "y_true": y_true,
        "y_pred": y_pred,
        "prob_normal": 1.0 - prob,
        "prob_pneumonia": prob,
        "patient_id": patients,
        "split": splits,
    })


def test_checklist_has_44_items():
    assert len(CLAIM_ITEMS) == 44
    assert [item[0] for item in CLAIM_ITEMS] == list(range(1, 45))


def test_report_covers_every_item():
    report = build_claim_report(_frame())
    assert len(report["items"]) == 44
    assert [item["no"] for item in report["items"]] == list(range(1, 45))
    assert sum(report["counts"].values()) == 44


def test_autofilled_items_are_populated():
    report = build_claim_report(_frame())
    by_no = {item["no"]: item for item in report["items"]}

    assert by_no[5]["status"] == "auto"
    assert "Retrospective" in by_no[5]["value"]
    assert by_no[21]["status"] == "auto"
    assert "200" in by_no[21]["value"]
    assert by_no[28]["status"] == "auto"
    assert "accuracy" in by_no[28]["value"].lower()
    assert by_no[37]["status"] == "auto"
    assert "Accuracy" in by_no[37]["value"]
    assert by_no[39]["status"] == "auto"
    assert "false positives" in by_no[39]["value"]


def test_item_20_reports_patient_overlap():
    report = build_claim_report(_frame())
    by_no = {item["no"]: item for item in report["items"]}
    assert by_no[20]["status"] == "auto"
    assert "NOT disjoint" in by_no[20]["value"]
    assert report["patient_overlap"]["n_shared_patients"] > 0


def test_narrative_items_require_author_input():
    report = build_claim_report(_frame())
    by_no = {item["no"]: item for item in report["items"]}
    for number in (1, 2, 3, 4, 36, 40, 41, 44):
        assert by_no[number]["status"] == "author"


def test_metadata_overrides_are_used():
    report = build_claim_report(
        _frame(),
        metadata={5: "Prospective", 40: "Single-centre, retrospective labels."},
    )
    by_no = {item["no"]: item for item in report["items"]}
    assert by_no[5]["value"] == "Prospective"
    assert by_no[40]["value"].startswith("Single-centre")
    assert by_no[40]["status"] == "auto"


def test_auc_and_calibration_are_reported():
    report = build_claim_report(_frame())
    assert report["auc"]["auc"] > 0.5
    assert 0.0 <= report["calibration"]["brier_score"] <= 1.0
    assert 0.0 <= report["calibration"]["expected_calibration_error"] <= 1.0


def test_missing_probability_column_skips_auc():
    frame = _frame().drop(columns=["prob_normal", "prob_pneumonia"])
    report = build_claim_report(frame)
    assert report["auc"] is None
    assert "AUC" not in {item["no"]: item["value"] for item in report["items"]}[28]


def test_markdown_contains_table_and_pending_section():
    report = build_claim_report(_frame())
    text = render_markdown(report)
    assert text.startswith("# CLAIM 2024 compliance report")
    assert text.count("| ") > 44
    assert "Items still to complete" in text
    assert "Tejani" in text


def test_write_claim_report_creates_both_files(tmp_path):
    report = build_claim_report(_frame())
    paths = write_claim_report(report, str(tmp_path))
    assert os.path.exists(paths["markdown"])
    assert os.path.exists(paths["json"])

    with open(paths["json"]) as handle:
        reloaded = json.load(handle)
    assert reloaded["n_images"] == 200
    assert len(reloaded["items"]) == 44


def test_calibration_perfect_and_uninformative():
    perfect = calibration_metrics([0, 1, 1, 0], [0.0, 1.0, 1.0, 0.0])
    assert perfect["brier_score"] == pytest.approx(0.0)
    assert perfect["expected_calibration_error"] < 0.2

    uninformative = calibration_metrics([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5])
    assert uninformative["brier_score"] == pytest.approx(0.25)


def test_report_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing column"):
        build_claim_report(pd.DataFrame({"image_path": ["a.jpeg"]}))
