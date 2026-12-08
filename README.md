# Pneumonia Detection with Vision Transformers — Statistical Rigour Edition

Vision Transformer (ViT-Base/16) for paediatric chest X-ray pneumonia
classification, with a **paired statistical comparison layer** that tests whether
architectural differences are real rather than a lucky test-set draw.

This repository accompanies the MSc dissertation **COM726** at Southampton Solent
University and is intended to be reusable: the statistics package works on any
pair of per-image prediction files, with or without the original models.

Beyond the paired tests, the project makes three contributions to the validity of
the reported result:

1. **QC-threshold leakage, measured rather than admitted.** The quality-control
   cut-offs are re-fitted under three protocols (`all-splits`, `train-only`,
   `none`), each protocol is retrained, and the difference is estimated on the
   test images the protocols share.
2. **Patient-level (cluster) inference.** Patient identifiers are recovered from
   the file names, the train/test patient overlap is quantified, and every
   confirmatory test is repeated with the patient — not the image — as the
   sampling unit, with the design effect reported.
3. **A generated CLAIM 2024 report.** The 44-item checklist is built from the
   prediction file, so sample sizes, intervals and failure counts cannot drift
   away from the analysis.

A power planner completes the set: it reports the minimum detectable odds ratio
at the observed number of discordant pairs, and the sample size a future external
cohort would need.

---

## Contents

| Path | What it is |
|---|---|
| `notebooks/pneumonia_vit_statistical_rigour.ipynb` | End-to-end Kaggle notebook: quality control, training, evaluation, prediction export, paired statistics, cluster inference, leakage experiment, power and CLAIM report |
| `pneumonia_stats/` | The statistical methods as an importable, tested package with a command-line interface |
| `docs/METHODS.md` | Method definitions, assumptions and full references |
| `tests/` | Unit tests checked against independent reference implementations |

---

## Reported results

From the dissertation run on the cleaned test set (the `all-splits` protocol):

| Metric | Value |
|---|---|
| Accuracy | **91.58%** |
| AUC | **0.965** |
| Sensitivity (PNEUMONIA recall) | 98% |
| Specificity (NORMAL recall) | 73% |
| Test set | 380 images (99 NORMAL / 281 PNEUMONIA) |

Re-running the notebook can produce slightly different values, because training is
stochastic and the training loop now restores the best-validation checkpoint
correctly (earlier versions used a shallow copy that was overwritten each epoch).
Report the numbers from your own run, not these.

Dataset-level facts that the notebook measures on every run:

| Quantity | Value |
|---|---|
| Test images sharing a patient with the training split | 320 of 624 (51.3%) |
| Test images clustered within the test set | 279 of 624 (44.7%, 82 patients, max 9) |
| Cleaned validation split | 13 images (16 raw) — noisy for checkpoint selection |

---

## Novelty contributions

### 1. QC-threshold leakage (Step 6.4)

Step 2 removes "low-quality" images using thresholds derived from the pooled
train + validation + test distribution, so a test image partly decides whether it
is removed. The notebook re-runs the whole pipeline under three pre-specified
protocols — `all-splits` (the submitted protocol), `train-only` (leakage-free) and
`none` (no filtering) — with identical hyperparameters and seed, and reports:

* how far each percentile cut-off moves between protocols;
* which test images are excluded under one protocol but not the other;
* each arm's accuracy on its own test set;
* the **paired** accuracy difference on the shared test images, at both image and
  patient level.

Set `RUN_QC_SENSITIVITY = False` in the configuration cell to run only the
primary arm; the notebook then reports that the experiment was not run instead of
silently omitting it.

### 2. Patient-level inference (Step 6.3)

The tests assume independent images; the public split is disjoint by image, not
by patient. The notebook derives patient identifiers from the file names
(`person1000_bacteria_2931.jpeg` → `person1000`, `IM-0115-0001.jpeg` → `IM-0115`),
reports the clustering structure and the train/test patient overlap, then repeats
the confirmatory tests with patients as the sampling unit: a **cluster bootstrap**
and a **CR1 cluster-robust McNemar** test. The **design effect** (cluster variance
÷ naive variance) shows how much the image-level standard errors understate
uncertainty.

Filename-derived identifiers are a documented proxy, not ground truth.

### 3. CLAIM 2024 report (Step 6.6)

The notebook generates a 44-item CLAIM checklist (Tejani et al., 2024) from the
prediction file: sample sizes, partition disjointness, metrics with uncertainty,
failure counts, software versions and calibration are filled automatically, and
every item that needs author input is listed explicitly. It is written as
`claim_report_2024.md` and `.json`.

### 4. Power and minimum detectable effect (Step 6.5)

McNemar's test draws power only from discordant pairs. For each comparison the
notebook reports the smallest conditional odds ratio the exact test would reject
with 80% power at the observed number of discordant pairs, and a planning table
for a future external cohort at the observed discordance rate.

---

## Quick start (statistics only — no GPU, no dataset)

Requires Python 3.9+.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m pneumonia_stats demo
pytest -q
```

`demo` simulates the 380-image cleaned test set, writes three prediction CSVs to
`demo_output/`, and runs every analysis on them. No data files are needed.

---

## Analysing your own models

Each model must be evaluated on **exactly the same test images**. Export one CSV
per model with these columns:

| Column | Required | Meaning |
|---|---|---|
| `image_path` | yes | Unique image identifier; must match across files |
| `y_true` | yes | Ground truth: `0` = NORMAL, `1` = PNEUMONIA |
| `y_pred` | yes | Predicted label: `0` or `1` |
| `prob_normal` | no | P(NORMAL) |
| `prob_pneumonia` | for AUC | P(PNEUMONIA) |
| `patient_id` | for cluster analysis | Patient identifier; derived from `image_path` when absent |
| `split` | no | Partition label, written by the notebook |

The notebook writes the ViT file as `test_predictions.csv`.

```bash
# 1. Confirm the two files cover the same test set
python -m pneumonia_stats check \
    --a resnet50_predictions.csv --b test_predictions.csv

# 2. Full report for one baseline vs the ViT, saved as JSON
python -m pneumonia_stats report \
    --a resnet50_predictions.csv --b test_predictions.csv \
    --json significance.json

# 3. Several baselines, with Holm-Bonferroni correction across the family
python -m pneumonia_stats compare \
    --a resnet50_predictions.csv vgg16_predictions.csv \
    --b test_predictions.csv
```

Individual tests are also available:

```bash
python -m pneumonia_stats mcnemar   --a A.csv --b B.csv
python -m pneumonia_stats delong    --a A.csv --b B.csv
python -m pneumonia_stats bootstrap --a A.csv --b B.csv --metric auc
python -m pneumonia_stats wilson    --csv test_predictions.csv
```

Novelty commands:

```bash
# Patient-level bootstrap and cluster-robust McNemar
python -m pneumonia_stats cluster --a A.csv --b B.csv

# Plan a study, or interpret one that has already run
python -m pneumonia_stats power --odds-ratio 2 --discordance-rate 0.17 --table
python -m pneumonia_stats power --odds-ratio 2 --discordant 115

# Generate a CLAIM 2024 checklist from a prediction file
python -m pneumonia_stats claim --csv test_predictions.csv --outdir claim/
```

> Paired tests are invalid if the two files were evaluated on different images,
> so `check` / `report` / `compare` / `cluster` refuse mismatched test sets. This
> includes the common mistake of pairing results from the original 624-image split
> with the cleaned 380-image split.

---

## Reproducing the full pipeline on Kaggle

1. **Create → Notebook**, then **File → Upload Notebook** and select
   `notebooks/pneumonia_vit_statistical_rigour.ipynb`.
2. **Add Data →** search for **Chest X-Ray Images (Pneumonia)** and add it.
   The notebook locates the dataset automatically, wherever Kaggle mounts it.
3. **Settings → Accelerator → GPU T4 x2**.
4. **Settings → Internet → On** (required: `timm` downloads the ImageNet weights).
5. **Run → Run All Cells**.

With `RUN_QC_SENSITIVITY = True` the notebook trains three models (one per QC
protocol), so expect roughly **1 hour** on a T4 rather than the 30–45 minutes of
the single-arm version. Setting it to `False` trains one model and skips Step 6.4.

The notebook writes:

| File | Contents |
|---|---|
| `test_predictions.csv` | Per-image ground truth, prediction, probabilities and `patient_id` |
| `statistical_results.json` | Every paired statistic, ready for an appendix |
| `cluster_inference.json` | Clustering structure, patient overlap, cluster-aware tests |
| `qc_leakage_results.json` | Threshold provenance, exclusion flips, paired protocol effect |
| `power_analysis.json` | Discordance rates, MDEs, external-cohort sample sizes |
| `claim_report_2024.md` / `.json` | CLAIM 2024 checklist |
| `pneumonia_vit_model.pth` | Model weights |
| `pneumonia_vit_complete.pth` | Full serialised model |
| `training_history.npy`, `evaluation_results.npy`, `model_info.npy` | Training artefacts |
| `training_summary.txt` | Human-readable summary |

If you hit CUDA out-of-memory, reduce `BATCH_SIZE` from 32 to 16 in the
configuration cell.

---

## Statistical methods

| Method | Purpose | Reference |
|---|---|---|
| Wilson score interval | 95% CI for accuracy, sensitivity, specificity | Newcombe (1998) |
| Exact McNemar test | Paired difference in correctness | Dietterich (1998) |
| Edwards-corrected χ² | Large-sample McNemar comparison | Edwards (1948) |
| Conditional odds ratio | Effect size for discordant pairs | — |
| DeLong paired AUC test | Difference between correlated ROC AUCs | DeLong et al. (1988); Sun & Xu (2014) |
| Paired bootstrap (10,000) | Distribution-free CI for Δaccuracy / ΔAUC | Efron & Tibshirani (1993) |
| Holm–Bonferroni | Family-wise error control across baselines | Holm (1979) |
| Cluster bootstrap | CI with patients, not images, resampled | Field & Welsh (2007); Cameron et al. (2008) |
| CR1 cluster-robust McNemar | Paired risk difference with cluster-robust variance | Liang & Zeger (1986) |
| Design effect | Inflation of variance caused by clustering | Kish (1965) |
| Exact McNemar power / MDE | Was the test able to detect the effect? | Connor (1987) |
| CLAIM 2024 checklist | Structured reporting compliance | Tejani et al. (2024) |

Full definitions and assumptions are in [`docs/METHODS.md`](docs/METHODS.md).

---

## Repository layout

```
.
├── .github/workflows/ci.yml        # tests on Python 3.10 and 3.11
├── CITATION.cff
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt                # analysis package
├── requirements-dev.txt            # + pytest
├── requirements-notebook.txt       # + torch, timm, jupyter
├── docs/
│   └── METHODS.md
├── notebooks/
│   └── pneumonia_vit_statistical_rigour.ipynb
├── pneumonia_stats/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── claim.py                    # CLAIM 2024 report generator
│   ├── cluster.py                  # cluster bootstrap, cluster-robust McNemar
│   ├── core.py                     # Wilson, McNemar, DeLong, bootstrap, Holm
│   ├── io.py
│   ├── patients.py                 # patient-ID recovery and overlap
│   └── power.py                    # McNemar power and MDE
└── tests/
    ├── test_claim.py
    ├── test_cli.py
    ├── test_cluster.py
    ├── test_core.py
    ├── test_io.py
    ├── test_patients.py
    └── test_power.py
```

---

## Tests and continuous integration

```bash
pytest -q
```

The suite (94 tests) cross-checks the implementation against independent
references:

* DeLong against a brute-force O(mn) implementation, and AUC against
  `sklearn.metrics.roc_auc_score` (ties included);
* Wilson intervals against published values;
* Holm against the textbook example;
* McNemar effect sizes hand-computed on a small table;
* pairing logic, including rejection of mismatched test sets;
* the cluster-robust McNemar variance against a hand-computed effective sample
  size, and its reduction to the image-level test when every image is its own
  patient;
* exact McNemar power against binomial sums, including a Monte-Carlo check and
  the `MIN_FEASIBLE_PAIRS` guard (the exact two-sided test cannot reject at
  α = 0.05 with fewer than 6 discordant pairs);
* CLAIM item counts, status assignment and Markdown/JSON rendering;
* patient-ID parsing for all three filename patterns.

`.github/workflows/ci.yml` runs the same suite on every push and pull request.

---

## Known limitations

* **Small validation split.** The cleaned validation set contains only 13 images
  (the source dataset provides 16), so checkpoint selection is noisy.
* **Patient identifiers are a proxy.** The public release ships no patient table;
  identifiers are parsed from file names. Distinct pathologies for the same
  patient may appear under different `person` numbers, and the reverse cannot be
  ruled out. The cluster analysis is therefore a lower bound on the clustering,
  and this is stated wherever it is used.
* **Partitions are disjoint by image, not by patient.** 51.3% of test images share
  a patient with training. The patient-level tests quantify the consequence; they
  do not remove it.
* **QC thresholds leak under the primary protocol.** The submitted result uses
  thresholds fitted on all splits. Step 6.4 measures the effect by retraining
  without the leak; the primary result is reported unchanged so that it remains
  comparable with the submitted dissertation.
* **Single-centre test set.** No external validation cohort is used; the power
  section states what one would need.
* **Bootstrap p-values** are approximate; McNemar and DeLong are the confirmatory
  tests.

---

## Citation

If you use this code, please cite the repository (see `CITATION.cff`) or the
associated dissertation.

## License

MIT — see [`LICENSE`](LICENSE).

## Disclaimer

Research and educational use only. This is **not** a clinical diagnostic device
and must not be used to inform patient care.
