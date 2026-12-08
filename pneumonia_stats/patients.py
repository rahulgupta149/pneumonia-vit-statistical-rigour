"""Recover patient identifiers from chest X-ray file names.

The Kaggle *Chest X-Ray Images (Pneumonia)* dataset (Kermany et al., 2018) does
not ship a patient table, but the file names encode it:

===============  ==============================  =====================
Class            Example file                    Patient identifier
===============  ==============================  =====================
NORMAL           ``IM-0115-0001.jpeg``           ``IM-0115``
NORMAL           ``NORMAL2-IM-1427-0001.jpeg``   ``NORMAL2-IM-1427``
PNEUMONIA        ``person1000_bacteria_2931.jpeg``  ``person1000``
PNEUMONIA        ``person100_bacteria_475.jpeg``    ``person100``
===============  ==============================  =====================

Some copies add a second suffix (``IM-0656-0001-0001.jpeg``), which is handled.

The identifiers are a *proxy*: the dataset is known to have imperfect
patient-level bookkeeping, so two different identifiers may belong to the same
person. Analyses that use them should say so.
"""

from __future__ import annotations

import os
import re
from typing import Iterable, Sequence

import pandas as pd

__all__ = [
    "PATIENT_COLUMN",
    "cluster_summary",
    "patient_id_from_path",
    "patient_overlap",
    "with_patient_ids",
]

PATIENT_COLUMN = "patient_id"

_PATTERNS = (
    re.compile(r"^(?P<id>person\d+)_", re.IGNORECASE),
    re.compile(r"^(?P<id>NORMAL2-IM-\d+)-\d+(?:-\d+)?$", re.IGNORECASE),
    re.compile(r"^(?P<id>IM-\d+)-\d+(?:-\d+)?$", re.IGNORECASE),
)


def patient_id_from_path(path: str) -> str | None:
    """Return the patient identifier encoded in ``path``, or ``None``.

    The match is case-insensitive and the result is lower-cased so that paths
    from different operating systems compare equal.
    """
    if not path:
        return None
    stem = os.path.splitext(os.path.basename(str(path)))[0]
    if not stem or stem.startswith("."):
        return None
    for pattern in _PATTERNS:
        match = pattern.match(stem)
        if match:
            return match.group("id").lower()
    return None


def with_patient_ids(
    frame: pd.DataFrame, path_column: str = "image_path"
) -> pd.DataFrame:
    """Return a copy of ``frame`` with a ``patient_id`` column added.

    Raises
    ------
    KeyError
        If ``path_column`` is absent.
    ValueError
        If any file name does not yield an identifier, because silently
        dropping those images would bias the cluster analysis.
    """
    if path_column not in frame.columns:
        raise KeyError(f"column '{path_column}' not found")
    out = frame.copy()
    out[PATIENT_COLUMN] = [patient_id_from_path(p) for p in out[path_column]]
    missing = out[PATIENT_COLUMN].isna()
    if missing.any():
        examples = out.loc[missing, path_column].head(3).tolist()
        raise ValueError(
            f"{int(missing.sum())} file name(s) did not match a known pattern, "
            f"for example: {examples}. Add a pattern to patients._PATTERNS or "
            "exclude these rows explicitly."
        )
    return out


def _counts(values: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def cluster_summary(patient_ids: Sequence[str]) -> dict:
    """Describe the clustering structure of a set of images.

    Returns the number of images, the number of distinct patients, how many
    patients contribute more than one image, and the largest cluster size.
    """
    counts = _counts(patient_ids)
    sizes = sorted(counts.values(), reverse=True)
    multi = [size for size in sizes if size > 1]
    total = len(patient_ids)
    return {
        "n_images": int(total),
        "n_patients": len(counts),
        "n_multi_image_patients": len(multi),
        "n_images_in_multi_image_patients": int(sum(multi)),
        "fraction_images_clustered": float(sum(multi) / total) if total else 0.0,
        "max_images_per_patient": int(sizes[0]) if sizes else 0,
        "mean_images_per_patient": float(total / len(counts)) if counts else 0.0,
        "largest_patients": [
            {"patient_id": patient, "n_images": count}
            for patient, count in sorted(
                counts.items(), key=lambda item: (-item[1], item[0])
            )[:5]
        ],
    }


def patient_overlap(
    patient_ids_a: Sequence[str],
    patient_ids_b: Sequence[str],
    label_a: str = "A",
    label_b: str = "B",
) -> dict:
    """Quantify patient-level overlap between two image collections.

    ``images_b_in_a`` counts images in B whose patient also appears in A. It is
    the number that matters: those images cannot be treated as independent of
    collection A.
    """
    ids_a = list(patient_ids_a)
    ids_b = list(patient_ids_b)
    set_a = set(ids_a)
    set_b = set(ids_b)
    shared = set_a & set_b
    images_b_in_a = sum(1 for patient in ids_b if patient in set_a)
    return {
        f"n_patients_{label_a}": len(set_a),
        f"n_patients_{label_b}": len(set_b),
        "n_shared_patients": len(shared),
        "fraction_patients_shared": (
            len(shared) / len(set_b) if set_b else 0.0
        ),
        f"n_images_{label_b}_sharing_patient_with_{label_a}": int(images_b_in_a),
        "fraction_images_shared": (
            images_b_in_a / len(ids_b) if ids_b else 0.0
        ),
        "shared_patients_examples": sorted(shared)[:10],
    }
