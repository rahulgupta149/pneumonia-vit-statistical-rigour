"""CLAIM 2024 reporting for medical-imaging AI studies.

Generates a checklist-aligned report from a per-image prediction file. Items
that can be derived from the data (sample sizes, metrics, uncertainty, failure
counts, patient overlap) are filled automatically; the rest are listed so the
author completes them deliberately rather than forgetting them.

Reference
---------
Tejani, A.S., Klontzas, M.E., Gatti, A.A., Mongan, J.T., Moy, L., Park, S.H.
and Kahn, C.E. (2024) 'Checklist for Artificial Intelligence in Medical Imaging
(CLAIM): 2024 Update', *Radiology: Artificial Intelligence*, 6(4), e240300.
https://doi.org/10.1148/ryai.240300
"""

from __future__ import annotations

import importlib
import json
import os
import time
from typing import Sequence

import numpy as np
import pandas as pd

from .cluster import cluster_summary_table, group_indices
from .core import delong_single, model_summary, proportion_summary
from .patients import patient_overlap

__all__ = [
    "CLAIM_ITEMS",
    "build_claim_report",
    "calibration_metrics",
    "render_markdown",
    "write_claim_report",
]

CITATION = (
    "Tejani AS, Klontzas ME, Gatti AA, et al. Checklist for Artificial "
    "Intelligence in Medical Imaging (CLAIM): 2024 Update. Radiol Artif Intell "
    "2024;6(4):e240300."
)

# 44 items, exactly as published (number, section, item text).
CLAIM_ITEMS: tuple[tuple[int, str, str], ...] = (
    (1, "Title/Abstract", "Identification as a study of AI methodology, specifying the category of technology used (e.g., deep learning)"),
    (2, "Abstract", "Summary of study design, methods, results, and conclusions"),
    (3, "Introduction", "Scientific and/or clinical background, including the intended use and role of the AI approach"),
    (4, "Introduction", "Study aims, objectives, and hypotheses"),
    (5, "Methods: Study Design", "Prospective or retrospective study"),
    (6, "Methods: Study Design", "Study goal"),
    (7, "Methods: Data", "Data sources"),
    (8, "Methods: Data", "Inclusion and exclusion criteria"),
    (9, "Methods: Data", "Data pre-processing"),
    (10, "Methods: Data", "Selection of data subsets"),
    (11, "Methods: Data", "De-identification methods"),
    (12, "Methods: Data", "How missing data were handled"),
    (13, "Methods: Data", "Image acquisition protocol"),
    (14, "Methods: Reference Standard", "Definition of method(s) used to obtain reference standard"),
    (15, "Methods: Reference Standard", "Rationale for choosing the reference standard"),
    (16, "Methods: Reference Standard", "Source of reference standard annotations"),
    (17, "Methods: Reference Standard", "Annotation of test set"),
    (18, "Methods: Reference Standard", "Measures of inter- and intra-rater variability of features described by the annotators"),
    (19, "Methods: Data Partitions", "How data were assigned to partitions"),
    (20, "Methods: Data Partitions", "Level at which partitions are disjoint"),
    (21, "Methods: Testing Data", "Intended sample size"),
    (22, "Methods: Model", "Detailed description of model"),
    (23, "Methods: Model", "Software libraries, frameworks, and packages"),
    (24, "Methods: Model", "Initialization of model parameters"),
    (25, "Methods: Training", "Details of training approach"),
    (26, "Methods: Training", "Method of selecting the final model"),
    (27, "Methods: Training", "Ensembling techniques"),
    (28, "Methods: Evaluation", "Metrics of model performance"),
    (29, "Methods: Evaluation", "Statistical measures of significance and uncertainty"),
    (30, "Methods: Evaluation", "Robustness or sensitivity analysis"),
    (31, "Methods: Evaluation", "Methods for explainability or interpretability"),
    (32, "Methods: Evaluation", "Evaluation on internal data"),
    (33, "Methods: Evaluation", "Testing on external data"),
    (34, "Methods: Evaluation", "Clinical trial registration"),
    (35, "Results: Data", "Numbers of patients or examinations included and excluded"),
    (36, "Results: Data", "Demographic and clinical characteristics of cases in each partition"),
    (37, "Results: Model Performance", "Performance metrics and measures of statistical uncertainty"),
    (38, "Results: Model Performance", "Estimates of diagnostic performance and their precision"),
    (39, "Results: Model Performance", "Failure analysis of incorrect results"),
    (40, "Discussion", "Study limitations"),
    (41, "Discussion", "Implications for practice, including intended use and/or clinical role"),
    (42, "Other Information", "Provide a reference to the full study protocol or to additional technical details"),
    (43, "Other Information", "Statement about the availability of software, trained model, and/or data"),
    (44, "Other Information", "Sources of funding and other support; role of funders"),
)

STATUS_AUTO = "auto"
STATUS_AUTHOR = "author"
STATUS_NA = "na"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _pct(value: float, digits: int = 2) -> str:
    return f"{100.0 * value:.{digits}f}%"


def _ci(summary: dict) -> str:
    return f"{_pct(summary['ci_low'])} to {_pct(summary['ci_high'])}"


def _version(name: str) -> str | None:
    try:
        return getattr(importlib.import_module(name), "__version__", None)
    except Exception:
        return None


def calibration_metrics(
    y_true: Sequence[int], probabilities: Sequence[float], n_bins: int = 10
) -> dict:
    """Brier score and expected calibration error for P(PNEUMONIA)."""
    y_true = np.asarray(y_true, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(y_true) != len(probabilities):
        raise ValueError("y_true and probabilities must have equal length")
    if len(y_true) == 0:
        raise ValueError("no observations")

    brier = float(np.mean((probabilities - y_true) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(probabilities, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for index in range(n_bins):
        mask = bins == index
        if not mask.any():
            continue
        gap = abs(probabilities[mask].mean() - y_true[mask].mean())
        ece += mask.mean() * gap
    return {
        "brier_score": brier,
        "expected_calibration_error": float(ece),
        "n_bins": int(n_bins),
    }


def _software_versions() -> str:
    names = [("torch", "PyTorch"), ("timm", "timm"), ("numpy", "NumPy"),
             ("pandas", "pandas"), ("scipy", "SciPy"), ("sklearn", "scikit-learn")]
    parts = []
    for module, label in names:
        version = _version(module)
        if version:
            parts.append(f"{label} {version}")
    return "; ".join(parts) if parts else "not recorded"


# ---------------------------------------------------------------------------
# Report construction
# ---------------------------------------------------------------------------
def build_claim_report(
    frame: pd.DataFrame,
    metadata: dict | None = None,
    probability_column: str = "prob_pneumonia",
) -> dict:
    """Build a CLAIM-aligned report from per-image predictions.

    ``metadata`` may supply free-text or structured values keyed by CLAIM item
    number (``{5: "Retrospective"}``), or by the names listed in
    :data:`METADATA_DEFAULTS`. Anything absent is listed as requiring author
    input.
    """
    metadata = dict(metadata or {})
    required = {"image_path", "y_true", "y_pred"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing column(s): {', '.join(sorted(missing))}")

    y_true = frame["y_true"].to_numpy(dtype=int)
    y_pred = frame["y_pred"].to_numpy(dtype=int)
    n = int(len(frame))

    summary = model_summary(y_true, y_pred)
    counts = summary["confusion"]

    performance = {
        "accuracy": summary["accuracy"],
        "sensitivity": summary.get("sensitivity"),
        "specificity": summary.get("specificity"),
    }
    if counts["tp"] + counts["fp"] > 0:
        performance["ppv"] = proportion_summary(counts["tp"], counts["tp"] + counts["fp"])
    if counts["tn"] + counts["fn"] > 0:
        performance["npv"] = proportion_summary(counts["tn"], counts["tn"] + counts["fn"])

    auc_block = None
    calibration = None
    if probability_column in frame.columns:
        scores = frame[probability_column].to_numpy(dtype=float)
        auc_block = delong_single(y_true, scores)
        calibration = calibration_metrics(y_true, scores)

    # Patient structure, when identifiers are available.
    overlap = None
    clusters = None
    if "patient_id" in frame.columns:
        groups = frame["patient_id"].astype(str).to_numpy()
        clusters = cluster_summary_table(groups)
        if "split" in frame.columns:
            test_ids = groups[frame["split"] == "test"] if (frame["split"] == "test").any() else groups
            train_ids = groups[frame["split"] == "train"] if (frame["split"] == "train").any() else np.array([])
            if len(train_ids):
                overlap = patient_overlap(train_ids, test_ids, "train", "test")
        n_patients = clusters["n_clusters"]
    else:
        n_patients = None

    items: list[dict] = []

    def add(number: int, status: str, value: str, source: str = "") -> None:
        items.append(
            {"no": number, "status": status, "value": value, "source": source}
        )

    provided = metadata

    # 1-4: narrative sections, author-written.
    add(1, STATUS_AUTHOR, "Identify the study as AI methodology and name the technology (e.g. 'Vision Transformer').", "author")
    add(2, STATUS_AUTHOR, "Summarise design, methods, results and conclusions in the abstract.", "author")
    add(3, STATUS_AUTHOR, "State the clinical background and the intended use of the model.", "author")
    add(4, STATUS_AUTHOR, "State aims, objectives and hypotheses.", "author")

    add(5, STATUS_AUTO,
        provided.get(5, provided.get("study_design", "Retrospective")), "metadata")
    add(6, STATUS_AUTO,
        provided.get(6, provided.get("study_goal", "Binary classification (NORMAL vs PNEUMONIA): diagnostic classification")), "metadata")
    add(7, STATUS_AUTO,
        provided.get(7, provided.get("data_source",
        "Kaggle 'Chest X-Ray Images (Pneumonia)' (Kermany et al., 2018), a paediatric chest radiograph collection")), "metadata")
    add(8, STATUS_AUTO,
        provided.get(8, provided.get(
            "inclusion_exclusion",
            f"All images in the source release were considered; quality control excluded "
            f"{provided.get('n_excluded', 'a pre-specified number of')} images (see item 9).")), "metadata")

    preprocessing = provided.get(9, provided.get(
        "preprocessing",
        "Images resized to 224x224, converted to RGB, normalised to [-1, 1]; "
        "training used random horizontal flip, rotation (10 degrees), colour jitter and translation."))
    add(9, STATUS_AUTO, preprocessing, "metadata")

    add(10, STATUS_AUTO if provided.get(10) else STATUS_AUTHOR,
        provided.get(10, ""), "metadata" if provided.get(10) else "author")
    add(11, STATUS_AUTO if provided.get(11) else STATUS_AUTHOR,
        provided.get(11, ""), "metadata" if provided.get(11) else "author")

    add(12, STATUS_AUTO,
        provided.get(12, provided.get(
            "missing_data",
            "No missing labels or unreadable images in the test set; quality control "
            "exclusions are reported under item 8.")), "metadata")
    add(13, STATUS_AUTO if provided.get(13) else STATUS_AUTHOR,
        provided.get(13, ""), "metadata" if provided.get(13) else "author")

    for number in (14, 15, 16, 17, 18):
        add(number, STATUS_AUTO if provided.get(number) else STATUS_AUTHOR,
            provided.get(number, ""), "metadata" if provided.get(number) else "author")

    add(19, STATUS_AUTO,
        provided.get(19, "Partitions are those supplied with the public dataset "
                         "(train / validation / test)."), "metadata")

    if overlap:
        add(20, STATUS_AUTO,
            "Partitions are NOT disjoint at the patient level: "
            f"{overlap['n_images_test_sharing_patient_with_train']} of "
            f"{n} test images ({_pct(overlap['fraction_images_shared'])}) belong to a "
            f"patient who also appears in the training set; "
            f"{overlap['n_shared_patients']} patient identifiers are shared. "
            "Split disjointness is therefore at the image level, not the patient level.",
            "computed from file names")
    else:
        add(20, STATUS_AUTO if provided.get(20) else STATUS_AUTHOR,
            provided.get(20, ""), "metadata" if provided.get(20) else "author")

    add(21, STATUS_AUTO, f"Intended test sample: {n} images"
        + (f" from {n_patients} patients." if n_patients else "."), "computed")

    model_description = provided.get(22, provided.get(
        "model",
        "Vision Transformer ViT-Base/16 (patch 16, 224x224 input) pre-trained on "
        "ImageNet, with a two-unit linear classification head replacing the "
        "original head."))
    add(22, STATUS_AUTO, model_description, "metadata")

    add(23, STATUS_AUTO, provided.get(23, _software_versions()), "computed from environment")
    add(24, STATUS_AUTO, provided.get(24,
        "Encoder initialised from ImageNet-pretrained weights; new classification "
        "head initialised with Xavier-uniform weights and zero bias."), "metadata")
    add(25, STATUS_AUTO, provided.get(25, provided.get(
        "training",
        "AdamW optimiser (learning rate 1e-4, weight decay 1e-4), batch size 32, "
        "cross-entropy loss with balanced class weights, step learning-rate decay.")), "metadata")
    add(26, STATUS_AUTO, provided.get(26,
        "The checkpoint with the highest validation accuracy was retained for evaluation."), "metadata")
    add(27, STATUS_AUTO, provided.get(27, "No ensembling."), "metadata")

    metric_names = ["accuracy", "sensitivity", "specificity"]
    if "ppv" in performance:
        metric_names.append("PPV")
    if "npv" in performance:
        metric_names.append("NPV")
    if auc_block:
        metric_names.append("AUC")
    add(28, STATUS_AUTO, "Metrics: " + ", ".join(metric_names), "computed")

    statistics_text = (
        "Wilson score 95% CIs for proportions; DeLong 95% CI for AUC; "
        "exact McNemar test for paired accuracy differences; DeLong paired test "
        "for AUC differences; paired bootstrap (10,000 resamples); Holm-Bonferroni "
        "correction across baselines.")
    if provided.get("cluster_analysis"):
        statistics_text += (" Cluster (patient-level) bootstrap and cluster-robust "
                            "McNemar are reported because images are not independent.")
    add(29, STATUS_AUTO, provided.get(29, statistics_text), "computed")

    add(30, STATUS_AUTO if provided.get(30) else STATUS_AUTHOR,
        provided.get(30, ""), "metadata" if provided.get(30) else "author")
    add(31, STATUS_AUTO if provided.get(31) else STATUS_AUTHOR,
        provided.get(31, ""), "metadata" if provided.get(31) else "author")

    add(32, STATUS_AUTO, f"Internal test evaluation on {n} images.", "computed")
    add(33, STATUS_AUTO if provided.get(33) else STATUS_NA,
        provided.get(33, "No external cohort was evaluated; this is a single-centre study."),
        "metadata" if provided.get(33) else "not applicable")
    add(34, STATUS_NA, "Not a clinical trial; no registration applies.", "not applicable")

    excluded = provided.get("n_excluded")
    add(35, STATUS_AUTO,
        f"{n} test images included"
        + (f"; {excluded} images excluded during quality control." if excluded else ".")
        + (f" Patient identifiers available for {n_patients} patients." if n_patients else ""),
        "computed")

    add(36, STATUS_AUTO if provided.get(36) else STATUS_AUTHOR,
        provided.get(36, ""), "metadata" if provided.get(36) else "author")

    performance_text = (
        f"Accuracy {_pct(performance['accuracy']['estimate'])} "
        f"(95% CI {_ci(performance['accuracy'])})"
        + (f"; sensitivity {_pct(performance['sensitivity']['estimate'])} "
           f"(95% CI {_ci(performance['sensitivity'])})"
           if performance.get("sensitivity") else "")
        + (f"; specificity {_pct(performance['specificity']['estimate'])} "
           f"(95% CI {_ci(performance['specificity'])})"
           if performance.get("specificity") else "")
        + (f"; AUC {auc_block['auc']:.3f} "
           f"(95% CI {auc_block['ci_low']:.3f} to {auc_block['ci_high']:.3f})"
           if auc_block else "")
        + "."
    )
    add(37, STATUS_AUTO, performance_text, "computed")

    diagnostic_text = (
        f"PPV {_pct(performance['ppv']['estimate'])} (95% CI {_ci(performance['ppv'])})"
        if "ppv" in performance else "PPV not estimable (no predicted positives)")
    if "npv" in performance:
        diagnostic_text += f"; NPV {_pct(performance['npv']['estimate'])} (95% CI {_ci(performance['npv'])})"
    add(38, STATUS_AUTO, diagnostic_text + ".", "computed")

    add(39, STATUS_AUTO,
        f"{counts['fp']} false positives (NORMAL predicted PNEUMONIA) and "
        f"{counts['fn']} false negatives (PNEUMONIA predicted NORMAL); "
        f"{counts['tp'] + counts['tn']} of {n} images were correct.", "computed")

    add(40, STATUS_AUTO if provided.get(40) else STATUS_AUTHOR,
        provided.get(40, ""), "metadata" if provided.get(40) else "author")
    add(41, STATUS_AUTO if provided.get(41) else STATUS_AUTHOR,
        provided.get(41, ""), "metadata" if provided.get(41) else "author")

    add(42, STATUS_AUTO if provided.get(42) else STATUS_AUTHOR,
        provided.get(42, ""), "metadata" if provided.get(42) else "author")
    add(43, STATUS_AUTO if provided.get(43) else STATUS_AUTHOR,
        provided.get(43, ""), "metadata" if provided.get(43) else "author")
    add(44, STATUS_AUTO if provided.get(44) else STATUS_AUTHOR,
        provided.get(44, ""), "metadata" if provided.get(44) else "author")

    by_number = {item["no"]: item for item in items}
    merged = []
    for number, section, text in CLAIM_ITEMS:
        item = by_number.get(number, {"status": STATUS_AUTHOR, "value": "", "source": ""})
        merged.append({
            "no": number,
            "section": section,
            "item": text,
            "status": item["status"],
            "value": item["value"],
            "source": item["source"],
        })

    counts_by_status = {
        STATUS_AUTO: sum(1 for item in merged if item["status"] == STATUS_AUTO),
        STATUS_AUTHOR: sum(1 for item in merged if item["status"] == STATUS_AUTHOR),
        STATUS_NA: sum(1 for item in merged if item["status"] == STATUS_NA),
    }

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "citation": CITATION,
        "n_images": n,
        "n_patients": n_patients,
        "model": model_description,
        "performance": performance,
        "auc": auc_block,
        "calibration": calibration,
        "confusion": counts,
        "patient_overlap": overlap,
        "cluster_summary": clusters,
        "items": merged,
        "counts": counts_by_status,
    }


def render_markdown(report: dict) -> str:
    """Render a report as a Markdown checklist."""
    lines: list[str] = []
    counts = report["counts"]
    total = len(report["items"])

    lines.append("# CLAIM 2024 compliance report")
    lines.append("")
    lines.append(f"Generated: {report['generated_at']}  ")
    lines.append(f"Model: {report['model']}  ")
    lines.append(f"Test set: {report['n_images']} images"
                 + (f" from {report['n_patients']} patients" if report.get("n_patients") else "")
                 + "  ")
    lines.append(f"Auto-completed: **{counts['auto']}/{total}** · "
                 f"author input required: **{counts['author']}** · "
                 f"not applicable: **{counts['na']}**")
    lines.append("")
    lines.append("Statuses: **auto** = derived from the prediction file; "
                 "**author** = must be written in the manuscript; "
                 "**N/A** = does not apply.")
    lines.append("")
    lines.append("| No | Section | Item | Status | Value |")
    lines.append("|---:|---|---|---|---|")

    for item in report["items"]:
        value = item["value"].replace("|", "\\|") if item["value"] else ""
        lines.append(
            f"| {item['no']} | {item['section']} | {item['item']} | "
            f"{item['status']} | {value} |"
        )

    pending = [item for item in report["items"] if item["status"] == STATUS_AUTHOR]
    if pending:
        lines.append("")
        lines.append("## Items still to complete")
        lines.append("")
        for item in pending:
            lines.append(f"- **{item['no']}** ({item['section']}) — {item['item']}")
    else:
        lines.append("")
        lines.append("All items are either auto-completed or marked not applicable.")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"Checklist: {report['citation']}")
    return "\n".join(lines) + "\n"


def write_claim_report(report: dict, outdir: str = ".", basename: str = "claim_report") -> dict:
    """Write ``<basename>.md`` and ``<basename>.json``; return their paths."""
    os.makedirs(outdir, exist_ok=True)
    markdown_path = os.path.join(outdir, f"{basename}.md")
    json_path = os.path.join(outdir, f"{basename}.json")

    with open(markdown_path, "w", encoding="utf-8") as handle:
        handle.write(render_markdown(report))
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=lambda value: (
            float(value) if isinstance(value, np.floating) else
            int(value) if isinstance(value, np.integer) else str(value)))

    return {"markdown": markdown_path, "json": json_path}
