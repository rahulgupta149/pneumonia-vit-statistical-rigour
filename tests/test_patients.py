"""Tests for patient-identifier recovery and overlap statistics."""

import pandas as pd
import pytest

from pneumonia_stats.patients import (
    cluster_summary,
    patient_id_from_path,
    patient_overlap,
    with_patient_ids,
)


@pytest.mark.parametrize(
    "path, expected",
    [
        ("person1000_bacteria_2931.jpeg", "person1000"),
        ("person100_bacteria_475.jpeg", "person100"),
        ("/kaggle/input/chest_xray/test/PNEUMONIA/person78_virus_146.jpeg", "person78"),
        ("IM-0115-0001.jpeg", "im-0115"),
        ("IM-0656-0001-0001.jpeg", "im-0656"),
        ("NORMAL2-IM-1427-0001.jpeg", "normal2-im-1427"),
        ("Person12_bacteria_1.JPEG", "person12"),
    ],
)
def test_patient_id_patterns(path, expected):
    assert patient_id_from_path(path) == expected


@pytest.mark.parametrize("path", ["", ".DS_Store", "random_image.jpeg", "scan.png"])
def test_patient_id_returns_none_for_unknown_names(path):
    assert patient_id_from_path(path) is None


def test_with_patient_ids_adds_column():
    frame = pd.DataFrame({"image_path": ["person1_bacteria_1.jpeg", "IM-0001-0001.jpeg"]})
    out = with_patient_ids(frame)
    assert out["patient_id"].tolist() == ["person1", "im-0001"]


def test_with_patient_ids_refuses_partial_parsing():
    frame = pd.DataFrame({"image_path": ["person1_bacteria_1.jpeg", "mystery.jpeg"]})
    with pytest.raises(ValueError, match="did not match"):
        with_patient_ids(frame)


def test_with_patient_ids_requires_path_column():
    with pytest.raises(KeyError):
        with_patient_ids(pd.DataFrame({"path": ["a.jpeg"]}))


def test_cluster_summary_counts_clusters():
    ids = ["p1", "p1", "p1", "p2", "p3", "p3"]
    summary = cluster_summary(ids)
    assert summary["n_images"] == 6
    assert summary["n_patients"] == 3
    assert summary["n_multi_image_patients"] == 2
    assert summary["n_images_in_multi_image_patients"] == 5
    assert summary["max_images_per_patient"] == 3
    assert summary["largest_patients"][0] == {"patient_id": "p1", "n_images": 3}


def test_patient_overlap_counts_images_not_just_patients():
    train = ["p1", "p1", "p2", "p3"]
    test = ["p1", "p1", "p1", "p4"]
    overlap = patient_overlap(train, test, "train", "test")
    assert overlap["n_shared_patients"] == 1
    assert overlap["n_images_test_sharing_patient_with_train"] == 3
    assert overlap["fraction_images_shared"] == pytest.approx(0.75)
    assert overlap["fraction_patients_shared"] == pytest.approx(0.5)
