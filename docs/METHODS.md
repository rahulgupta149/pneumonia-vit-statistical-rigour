# Statistical methods

This document defines every test implemented in `pneumonia_stats` and used in
the notebook. Sections 1–5 form the **paired comparison layer**: every model is
scored on exactly the same images, so per-image correlation is preserved.
Sections 6–9 cover the three validity contributions — patient-level (cluster)
inference, the QC-threshold leakage experiment, and the generated CLAIM 2024
report — plus the power planner that states what the test set could detect.

Labels: `0 = NORMAL`, `1 = PNEUMONIA`. Significance level α = 0.05, two-sided,
unless stated otherwise.

---

## 1. Wilson score interval

For a proportion with `s` successes out of `n`, the Wilson interval is

```
        p + z²/(2n) ± z·sqrt( p(1-p)/n + z²/(4n²) )
  CI =  -------------------------------------------
                    1 + z²/n
```

where `p = s/n` and `z = 1.95996` for 95%. Unlike the Wald interval, coverage
remains close to nominal when `p` approaches 0 or 1, or when `n` is small.

Used for accuracy, sensitivity and specificity.

**Reference:** Newcombe (1998).

---

## 2. McNemar's test

### 2.1 The paired 2×2 table

Comparing baseline A with challenger B on the same `n` images:

|                | B correct | B wrong |
|----------------|-----------|---------|
| **A correct**  | a         | b (n10) |
| **A wrong**    | c (n01)   | d       |

Only the discordant pairs `b` and `c` carry information about the difference;
images both models classify correctly (or both incorrectly) cancel out.

### 2.2 Test statistic

Exact two-sided test:

```
p = P( X ≤ min(b, c) ) + P( X ≥ max(b, c) ),   X ~ Binomial(b + c, 0.5)
```

This is the primary test because it does not rely on a large-sample
approximation.

The Edwards continuity-corrected χ² statistic is reported alongside:

```
χ² = (|b − c| − 1)² / (b + c),   df = 1
```

### 2.3 Effect sizes

* **Risk difference** — the accuracy difference in percentage points:

  ```
  Δ = (c − b) / n
  ```

  with an asymptotic Wald 95% CI for paired proportions:

  ```
  SE = sqrt( b + c − (c − b)²/n ) / n
  ```

* **Conditional odds ratio** — how much more likely B is to be right on a
  discordant pair:

  ```
  OR = c / b        (> 1 favours B)
  ```

  The interval is obtained by applying an exact Clopper–Pearson interval to
  `c / (b + c)` and transforming the bounds to the odds scale. When `b = 0` or
  `c = 0`, the corresponding bound is reported as infinite.

**Reference:** Dietterich (1998); Edwards (1948).

---

## 3. DeLong's test for two correlated ROC AUCs

For model `k`, let `X` denote scores on positive images (m of them) and `Y`
scores on negative images (n of them). Define the placement values

```
V10_i = (1/n) Σ_j  ψ(X_i, Y_j)        for each positive i
V01_j = (1/m) Σ_i  ψ(X_i, Y_j)        for each negative j

ψ(x, y) = 1 if x > y,  0.5 if x = y,  0 otherwise
```

The AUC is `mean(V10) = mean(V01)`, and its variance is

```
Var(AUC) = Var(V10)/m + Var(V01)/n
```

For two models the covariance is

```
Cov(AUC₁, AUC₂) = Cov(V10¹, V10²)/m + Cov(V01¹, V01²)/n
```

and the test statistic is

```
z = (AUC₂ − AUC₁) / sqrt( Var(AUC₁) + Var(AUC₂) − 2·Cov(AUC₁, AUC₂) )
```

with a two-sided normal p-value.

The implementation uses the fast mid-rank formulation of Sun & Xu (2014),
which is algebraically identical to DeLong's original algorithm but runs in
`O((m+n) log(m+n))`. Ties are handled with mid-ranks, so the AUC matches
`sklearn.metrics.roc_auc_score` exactly.

**References:** DeLong, DeLong & Clarke-Pearson (1988); Sun & Xu (2014).

---

## 4. Paired percentile bootstrap

For `B = 10,000` iterations:

1. Draw `n` indices with replacement from `{1, …, n}`.
2. Score **both** models on the same resampled images.
3. Record `Δ* = metric(B) − metric(A)`.

The 2.5th and 97.5th percentiles of `Δ*` form the 95% interval. The two-sided
bootstrap p-value reported here is

```
p ≈ 2 · min( P(Δ* ≤ 0), P(Δ* ≥ 0) )
```

and is approximate; it is included for completeness, not as a confirmatory test.
Resamples containing a single class have an undefined AUC and are skipped (the
count is reported).

A fixed seed makes the procedure reproducible.

**Reference:** Efron & Tibshirani (1993).

---

## 5. Holm–Bonferroni correction

When the ViT is compared with `k` baselines, each family of tests (McNemar, and
separately DeLong) is corrected as follows:

1. Sort the raw p-values ascending: `p₍₁₎ ≤ … ≤ p₍ₖ₎`.
2. Adjusted value for rank `i`:

   ```
   p̃₍i₎ = max( p̃₍i−1₎, (k − i + 1)·p₍i₎ )
   ```

3. Truncate at 1.

Holm controls the family-wise error rate under arbitrary dependence between
tests, and is uniformly more powerful than plain Bonferroni.

**Reference:** Holm (1979).

---

## 6. Patient-level (cluster) inference

### 6.1 Why the image is not the sampling unit

Every test above assumes the `n` test images are independent observations. In
this dataset they are not: a patient contributes several images, and the public
split is disjoint by image rather than by patient. If a patient's images tend to
be classified the same way, the effective sample size is closer to the number of
patients than to the number of images, and image-level standard errors are too
small.

Patient identifiers are recovered from the file names:

| Pattern | Example | Identifier |
|---|---|---|
| `personN_...` | `person1000_bacteria_2931.jpeg` | `person1000` |
| `IM-xxxx-NNNN[-NNNN]` | `IM-0115-0001.jpeg` | `IM-0115` |
| `NORMAL2-IM-xxxx-NNNN` | `NORMAL2-IM-1427-0001.jpeg` | `NORMAL2-IM-1427` |

This is a proxy, not a ground-truth identifier: the release ships no patient
table, and the same patient may appear under more than one prefix. Where a name
cannot be parsed it is treated as its own patient, which is the conservative
choice (it never merges two clusters by accident, so the design effect is not
exaggerated).

### 6.2 Cluster bootstrap

For `B = 10,000` iterations:

1. Draw `G` clusters (patients) with replacement, where `G` is the number of
   distinct patients.
2. Pool every image belonging to the drawn patients.
3. Score **both** models on that pooled sample and record `Δ*`.

The 2.5th and 97.5th percentiles of `Δ*` form the 95% interval. Because whole
patients move together, the within-patient correlation is carried into the
interval. Resamples that contain only one class have an undefined AUC and are
skipped; the count is reported.

**References:** Field & Welsh (2007); Cameron, Gelbach & Miller (2008).

### 6.3 Cluster-robust McNemar

Let `δᵢ = 1{B correct on image i} − 1{A correct on image i}`, so the estimand is
`D = mean(δ)`, the same risk difference as in §2.3. Partition the images into
`G` patient clusters, and let `s_g` be the sum of `δ` within cluster `g` and
`n_g` its size. The CR1 sandwich variance is

```
r_g = s_g − n_g · D
Var_cluster(D) = G/(G−1) · Σ_g r_g² / n²
```

and the test statistic is `z = D / sqrt(Var_cluster(D))` with a two-sided normal
p-value. The naive image-level variance used for comparison is

```
Var_iid(D) = ( p01 + p10 − (p01 − p10)² ) / n
```

where `p01` and `p10` are the discordant proportions. With one image per patient
the two variances coincide and the test reduces to the usual large-sample
McNemar comparison.

**References:** Liang & Zeger (1986); McNemar (1947).

### 6.4 Design effect

The design effect (Kish, 1965) is the ratio

```
DE = Var_cluster(D) / Var_iid(D)
```

and the effective sample size is `n / DE`. `DE = 1` means clustering is
irrelevant; `DE = 3` means the naive standard error is about 58% of the truth and
image-level p-values are correspondingly optimistic. Whenever the image-level and
patient-level tests disagree, both are reported and the disagreement is treated
as a finding rather than resolved silently.

---

## 7. QC-threshold leakage experiment

Step 2 fits the quality-control cut-offs on percentiles computed over the pooled
train + validation + test distribution. A test image therefore influences the
rule that decides whether it is excluded — a form of leakage in the sense of
Kaufman et al. (2012) and Kapoor & Narayanan (2023).

Three protocols are pre-specified:

| Protocol | Reference distribution for the thresholds | Interpretation |
|---|---|---|
| `all-splits` | train + validation + test | the submitted protocol |
| `train-only` | training split only, applied unchanged elsewhere | leakage-free |
| `none` | no quality filtering | upper bound on retention |

The comparison is made in two stages:

1. **Provenance and exclusion flips.** For each protocol the fitted thresholds
   are recorded, and the test images excluded by one protocol but not the other
   are listed. This is the direct footprint of the leakage and needs no training.
2. **Downstream effect.** Each protocol is retrained with identical
   hyperparameters and seed. Two accuracies are reported for every arm: its own
   retained test set (the number a paper would quote) and the **shared** test
   images. Only the shared-image comparison is paired, so it is the one that
   isolates the protocol effect from the change in test-set composition.

The submitted protocol remains the primary result; `train-only` is the
leakage-free replication, and the difference between them is the estimated size
of the leakage effect.

**References:** Kaufman et al. (2012); Kapoor & Narayanan (2023).

---

## 8. Power and minimum detectable effect

McNemar's test draws its power only from discordant pairs, so what matters is not
`n` but `m = n01 + n10`. Under the alternative the discordant pairs are binomial
with success probability

```
π = OR / (1 + OR)
```

where `OR = n01/n10` is the conditional odds ratio. The exact two-sided test
rejects for counts `k` in the region `R(α, m)` defined by

```
2 · min( P(X ≤ k), P(X ≥ k) ) ≤ α,   X ~ Binomial(m, 0.5)
```

so the power at a given effect is

```
power(m, OR) = Σ_{k ∈ R} Binomial(k; m, π)
```

The **minimum detectable odds ratio** is the smallest `OR` for which
`power(m, OR) ≥ 1 − β`, found by geometric bisection because power increases
monotonically in `OR`. The **required number of discordant pairs** is the
smallest `m` reaching the target power, and the required test-set size is
`m / r` where `r` is the expected discordance rate.

This is the defensible alternative to post-hoc power, which is a monotone
function of the p-value and adds no information: it states what the study could
have detected, and how large a future cohort would need to be.

**Reference:** Connor (1987).

---

## 9. CLAIM 2024 compliance report

CLAIM (Tejani et al., 2024) is a 44-item reporting checklist for medical-imaging
AI studies. The generator assigns every item one of three statuses:

| Status | Meaning |
|---|---|
| `auto` | derived from the prediction file, the notebook run or the dataset |
| `author` | requires information only the author has (funding, protocol, clinical role) |
| `na` | does not apply (e.g. trial registration for a retrospective analysis) |

Automatable items include sample sizes and class counts (21, 35), partition
disjointness (20, answered with the measured patient overlap), metrics with 95%
intervals (28, 37, 38), failure counts (39), software versions (23) and
calibration (Brier score and expected calibration error). Because the values are
read from the same prediction file the statistics are computed from, the report
cannot drift away from the analysis.

**Reference:** Tejani et al. (2024).

---

## 10. Assumptions and interpretation

* **Paired observations.** Both models must be evaluated on identical images.
  The package rejects mismatched test sets rather than silently comparing
  unpaired results.
* **Independent images.** Bootstrap and asymptotic intervals in §2–§4 assume
  images are independent samples. §6 relaxes this by treating the patient as the
  sampling unit; the image-level and patient-level results are reported together
  with the design effect, and the patient-level result is quoted when they
  disagree.
* **Fixed test set.** All inference conditions on the cleaned test set. The
  quality-control step is therefore part of the data definition, not of the
  sampling model — which is exactly why §7 measures the effect of the
  threshold-fitting protocol by retraining rather than by conditioning it away.
* **Multiple comparisons.** Report the Holm-adjusted p-values when more than one
  baseline is compared. Raw p-values may be shown for transparency but should
  not drive the conclusion.
* **Effect sizes over p-values.** With n = 380, small differences can be
  statistically significant. Report the risk difference and its interval
  alongside every p-value.

---

## References

Cameron, A.C., Gelbach, J.B. & Miller, D.L. (2008) 'Bootstrap-based improvements
for inference with clustered errors', *Review of Economics and Statistics*,
90(3), pp. 414–427.

Connor, R.J. (1987) 'Sample size for testing differences in proportions for the
paired-sample design', *Biometrics*, 43(1), pp. 207–211.

DeLong, E.R., DeLong, D.M. & Clarke-Pearson, D.L. (1988) 'Comparing the areas
under two or more correlated receiver operating characteristic curves: a
nonparametric approach', *Biometrics*, 44(3), pp. 837–845.

Dietterich, T.G. (1998) 'Approximate statistical tests for comparing supervised
classification learning algorithms', *Neural Computation*, 10(7), pp. 1895–1923.

Edwards, A.L. (1948) 'Note on the "correction for continuity" in testing the
significance of the difference between matched pairs', *Journal of Educational
Psychology*, 39(8), pp. 490–494.

Efron, B. & Tibshirani, R.J. (1993) *An Introduction to the Bootstrap*. New York:
Chapman & Hall.

Field, C.A. & Welsh, A.H. (2007) 'Bootstrapping clustered data', *Journal of the
Royal Statistical Society: Series B*, 69(3), pp. 369–390.

Holm, S. (1979) 'A simple sequentially rejective multiple test procedure',
*Scandinavian Journal of Statistics*, 6(2), pp. 65–70.

Kapoor, S. & Narayanan, A. (2023) 'Leakage and the reproducibility crisis in
machine-learning-based science', *Patterns*, 4(9), 100804.

Kaufman, S., Rosset, S., Perlich, C. & Stitelman, O. (2012) 'Leakage in data
mining: formulation, detection, and avoidance', *ACM Transactions on Knowledge
Discovery from Data*, 6(4), pp. 1–21.

Kermany, D.S., Goldbaum, M., Cai, W., Valentim, C.C.S., Liang, H., Baxter, S.L.,
McKeown, A., Yang, G., Wu, X., Yan, F., Dong, J., Prasadha, M.K., Pei, J., Ting,
M.Y.L., Zhu, J., Li, C., Hewett, S., Dong, J., Ziyar, I., Shi, A., Zhang, R.,
Zheng, L., Hou, R., Shi, W., Fu, X., Duan, Y., Huu, V.A.N., Wen, C., Zhang, E.D.,
Zhang, C.L., Li, O., Wang, X., Singer, M.A., Sun, X., Xu, J., Tafreshi, A., Lewis,
M.A., Xia, H. & Zhang, K. (2018) 'Identifying medical diagnoses and treatable
diseases by image-based deep learning', *Cell*, 172(5), pp. 1122–1131.

Kish, L. (1965) *Survey Sampling*. New York: Wiley.

Liang, K.-Y. & Zeger, S.L. (1986) 'Longitudinal data analysis using generalized
linear models', *Biometrika*, 73(1), pp. 13–22.

McNemar, Q. (1947) 'Note on the sampling error of the difference between
correlated proportions or percentages', *Psychometrika*, 12(2), pp. 153–157.

Newcombe, R.G. (1998) 'Two-sided confidence intervals for the single proportion:
comparison of seven methods', *Statistics in Medicine*, 17(8), pp. 857–872.

Sun, X. & Xu, W. (2014) 'Fast implementation of DeLong's algorithm for comparing
the areas under correlated receiver operating characteristic curves', *IEEE
Signal Processing Letters*, 21(11), pp. 1389–1393.

Tejani, A.S., Klontzas, M.E., Gatti, A.A., Mongan, J.T., Moy, L., Park, S.H. &
Kahn, C.E. (2024) 'Checklist for Artificial Intelligence in Medical Imaging
(CLAIM): 2024 update', *Radiology: Artificial Intelligence*, 6(4), e240300.

Wilson, E.B. (1927) 'Probable inference, the law of succession, and statistical
inference', *Journal of the American Statistical Association*, 22(158),
pp. 209–212.
