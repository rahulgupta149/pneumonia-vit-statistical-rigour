"""Paired statistical analysis for pneumonia classification models.

The package implements the statistical-rigour layer of the dissertation:
Wilson intervals, exact McNemar tests, DeLong's paired AUC test, a paired
bootstrap and Holm-Bonferroni correction — extended with patient-level
(cluster) inference, a McNemar power planner and CLAIM 2024 reporting.
"""

from .claim import (
    CLAIM_ITEMS,
    build_claim_report,
    calibration_metrics,
    render_markdown,
    write_claim_report,
)
from .cluster import cluster_bootstrap, cluster_summary_table, mcnemar_cluster
from .core import (
    DEFAULT_ALPHA,
    DEFAULT_N_RESAMPLES,
    DEFAULT_SEED,
    auc_midrank,
    clopper_pearson,
    confusion_counts,
    delong_paired,
    delong_single,
    holm_adjust,
    mcnemar_exact,
    model_summary,
    paired_bootstrap,
    proportion_summary,
    wilson_interval,
)
from .io import (
    ALL_COLUMNS,
    PROBABILITY_COLUMN,
    REQUIRED_COLUMNS,
    PredictionFileError,
    align_predictions,
    load_predictions,
)
from .patients import (
    PATIENT_COLUMN,
    cluster_summary,
    patient_id_from_path,
    patient_overlap,
    with_patient_ids,
)
from .power import (
    minimum_detectable_odds_ratio,
    mcnemar_power,
    plan,
    required_discordant_pairs,
    required_images,
)

__version__ = "1.1.0"

__all__ = [
    "ALL_COLUMNS",
    "CLAIM_ITEMS",
    "DEFAULT_ALPHA",
    "DEFAULT_N_RESAMPLES",
    "DEFAULT_SEED",
    "PATIENT_COLUMN",
    "PROBABILITY_COLUMN",
    "PredictionFileError",
    "REQUIRED_COLUMNS",
    "__version__",
    "align_predictions",
    "auc_midrank",
    "build_claim_report",
    "calibration_metrics",
    "clopper_pearson",
    "cluster_bootstrap",
    "cluster_summary",
    "cluster_summary_table",
    "confusion_counts",
    "delong_paired",
    "delong_single",
    "holm_adjust",
    "load_predictions",
    "mcnemar_cluster",
    "mcnemar_exact",
    "mcnemar_power",
    "minimum_detectable_odds_ratio",
    "model_summary",
    "paired_bootstrap",
    "patient_id_from_path",
    "patient_overlap",
    "plan",
    "proportion_summary",
    "render_markdown",
    "required_discordant_pairs",
    "required_images",
    "wilson_interval",
    "with_patient_ids",
    "write_claim_report",
]
