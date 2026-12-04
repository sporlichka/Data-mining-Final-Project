---
title: "The Gender Wage Gap in US Labor-Market Data: A Data Mining Analysis"
author: "Danis Tabachnyy, Tastemir Talgat, Stanislav Lee"
date: "December 2026"
geometry: "margin=2cm"
fontsize: 11pt
colorlinks: true
toc: false
---

# 1. Problem Definition

The gender wage gap — the difference in average earnings between men and women — is one of the most studied
issues in the US labor market. Despite anti-discrimination legislation, women earn noticeably less than men on
average, even after accounting for experience, education, and employment status. Quantifying this gap and
decomposing it into an "explained" part (driven by observable characteristics such as education, experience,
industry, occupation, and hours worked) and an "unexplained" part matters for anti-discrimination policy,
corporate pay-equity practice, and understanding whether the gap is narrowing over time.

**Project objectives:** (1) build a model that predicts a worker's wage from demographic, educational, and
occupational characteristics; (2) quantify the raw gender wage gap and estimate how much of it is explained by
other features versus attributable to sex itself; (3) identify which factors have the strongest effect on wage
level and on the size of the gender gap; (4) track how the gap evolves over time (1981–2013).

**Research questions.**

- **RQ1.** How large is the raw gender wage gap in the CPS data, and has it narrowed over time (1981 → 2013)?
- **RQ2.** What share of the gap is explained by observable features (education, experience, hours, occupation,
  industry, region), and what share remains unexplained after controlling for them?
- **RQ3 (hypothesis).** Sex remains a statistically and practically significant wage predictor even after
  education, experience, industry, and occupation are included in the model.
- **RQ4.** Which feature groups have the highest predictive power for wage, and does feature importance differ
  between men and women?

**Why this dataset.** The Current Population Survey (CPS) microdata is the primary US labor-market statistics
source, used both on Kaggle and in professional labor-economics research on the gender wage gap (e.g. Blau and
Kahn, 2017). It already contains variables directly relevant to the topic (`sex`, `incwage`, `realhrwage`,
`potexp`, `educ99`, ~40 occupation/industry dummies, region dummies), satisfies the course's size requirement
(344,287 records, 234 features; required: at least 40,000 records, at least 15 features), spans 1981–2013 (enabling a time-trend
analysis), and maps naturally onto a regression problem with room for feature-importance analysis afterward.

# 2. Dataset Description

- **Source:** Current Population Survey — Gender Pay Gap Dataset, Kaggle (fedesoriano), originally IPUMS CPS
  microdata.
- **Size:** 344,287 records, 234 columns, spanning survey years 1981, 1990, 1999, 2007, 2009, 2011, 2013.
  Population: employed persons only.
- **Target variable:** `ln_realhrwage` — the natural log of real (inflation-adjusted) hourly wage. The log scale
  is standard practice in wage-gap research (the Mincer equation): it reduces strong right-skew (skewness drops
  from 572 to 0.08) and lets regression coefficients read as approximate percentage wage differences.
- **Key predictor:** `sex` (1 = male, 2 = female) / `female` (0/1 dummy).
- **Feature types:** a mix of continuous numeric variables (age, experience, hours worked), binary dummies
  (~40 occupation/industry indicators, region, race, marital status), and a few multi-category nominal fields
  (education code, race, nativity).
- **Missing values:** concentrated in a handful of columns collected only in some survey years — `citizen`
  (87.1%), `nativity` (25.5%), `educ99` (25.4%), `union` (12.3%); ~210 of 234 columns have no missing values at
  all.
- **Class distribution:** sex is balanced (51.1% men, 48.9% women). Race is imbalanced (White 69.8%, Black 14.3%,
  other 6.3–9.6%). Occupation is unevenly distributed and gender-segregated (e.g. Office/Admin Support is 78%
  female, Construction/Extraction is 3% female).
- **Raw gap at a glance:** mean annual wage income is \$47,730 (men) vs. \$31,437 (women) — about 34% less;
  median real hourly wage is \$20.45 vs. \$15.14 — the gap persists on an hourly basis, so it is not purely a
  function of women working fewer hours.

# 3. Data Preprocessing

All preprocessing ran on the raw 344,287 × 233 matrix, producing a model-ready set of 96 base features
(275,429 train / 68,858 test rows after an 80/20 split stratified by `female`, seed 42). The GPG-003 test file
was sealed after the split and used only once, for the final model evaluation in Section 7.

- **Duplicates:** 0 exact duplicate rows found; none removed.
- **Missing values:** 23 columns with >50% missingness (mostly `unmatched_*`, pre-2000 occupation/industry code
  variants collected in only a few survey years) were dropped outright — imputing them would invent values for
  entire survey waves. Columns missing "by design" (not asked in every CPS wave — `nativity`, `educ99`, `union`,
  `bpl`/`mbpl`/`fbpl`, etc., 12–26% missing) were filled with an explicit "Unknown" sentinel code plus a
  `*_missing` indicator column, rather than imputed with mean/mode, since dropping those rows would remove whole
  survey years and distort the 1981–2013 trend. Columns with negligible (<1%) missingness and no year pattern
  (`metro`, `hispan`, `ind1990`) were mode-imputed.
- **Outliers:** CPS top-codes `incwage` at a yearly cap; rather than deleting these censored rows (which would
  understate the gap, since men hit the cap more often), we flagged them with `top_coded` and kept them. The
  target itself, `ln(realhrwage)`, was winsorized at the 1st/99th percentiles ($4.03–$87.70/h; 6,872 values
  clipped) to limit the leverage of implausible near-zero/near-infinite hourly wages on the regression, while an
  unwinsorized copy was kept for reference.
- **Feature derivation / consistency:** `edu_group` (Below bachelor's / Bachelor's / Advanced) was derived from
  the complete `ba`/`adv` dummies, since `educ99` itself is missing for entire survey years. No rows had
  impossible ages or negative potential experience in this cleaned extract.
- **Encoding:** nominal variables with no natural order (race, marital status, nativity, class of worker,
  education code, detailed occupation group) were one-hot encoded with `drop_first=True`; 21 exactly collinear
  dummy columns (exhaustive sets that are linear combinations of the rest) were then dropped to keep OLS
  well-defined. Pre-existing binary dummies (region, ~40 occupation/industry indicators) were left as-is.
- **Scaling:** `StandardScaler`, fit on the training split only and applied to both splits, was used for the 13
  continuous numeric features (age, experience, hours, year, etc.); tree-based models do not need this, so an
  unscaled copy of the cleaned data was also kept.
- **Feature selection (leakage control):** 99 raw helper/income columns (`o_*` unedited originals, `q*` imputation
  flags, other income fields) and 28 nominal code/ID columns (plus `un_lnrealwg`, the uncensored target itself)
  were excluded from the model feature set as either redundant or outright target leakage.

# 4. Exploratory Data Analysis

Key statistics and tests (full detail in `docs/results/GPG-004_findings.md`, 10 figures in `docs/figures/GPG-004/`):

- The raw gender gap is substantial on both an annual (32.8% mean) and hourly (22.8% mean, geometric) basis, and
  it **narrowed steadily from 1981 to 2013** (Figure 1): the weighted geometric-mean hourly gap fell from 38.0% in
  1981 to 17.5% in 2013 (linear trend −0.61 pp/year, R² = 0.97, p = 6.8e-05).
- One-way ANOVA ranks education (`edu_group`, eta-squared = 0.164) and occupation (`adj_occ2name`, eta-squared = 0.129) as the
  strongest categorical drivers of log wage — both well above sex alone (eta-squared = 0.052, Cohen's d = 0.47, Welch
  t = 137.6, p < 1e-300).
- **The gap grows with career length** (Figure 2): 7.3% at 0–4 years of potential experience versus 28.3% at
  25–29 years — men's wage profiles rise more steeply with experience than women's.
- **Occupational segregation is severe and correlates with pay** (Figure 3): a chi-squared test of sex × occupation gives
  Cramér's V = 0.46 (p < 1e-300), and occupations with a higher female share tend to pay more (Spearman rho = 0.17)
  — a reminder that segregation's net effect on the raw gap is not simply "women are pushed into worse-paid
  jobs."
- Education raises wages for both sexes, but a gap of 23–26% remains at every education level (two-way ANOVA
  sex × education interaction p = 1.4e-30).
- Adding controls to a simple OLS model only partly closes the gap (Figure 4): the `female` coefficient moves from
  −0.277 (raw) to −0.240 after year, education, experience, hours, occupation, region, race, and marital status
  are all added — controls explain roughly 13% of the raw log gap, leaving ~87% unexplained (RQ2/RQ3 preview).
- Top-coding (men hit the CPS wage cap far more often than women, 0.4% vs. 0.0%) means the measured gap is
  probably an *understatement*; with n ~ 344k, conclusions rely on effect sizes rather than p-values alone.

![Figure 1 — The gender wage gap narrows between 1981 and 2013.](figures/GPG-004/06_gap_over_time.png){width=70%}

![Figure 2 — The gap widens with potential experience; men's wage profile is steeper.](figures/GPG-004/08_experience_profile_and_gap.png){width=78%}

![Figure 3 — Occupations are gender-segregated, and female-dominated occupations pay more.](figures/GPG-004/09_occupational_segregation.png){width=65%}

![Figure 4 — The `female` OLS coefficient barely moves as controls are added.](figures/GPG-004/10_gap_with_controls.png){width=65%}

# 5. Feature Engineering

Starting from the 96 cleaned base features, two new features were engineered and tested against the existing set
(full detail in `docs/results/GPG-005_findings.md`):

- **`occ_pct_female`** — the female share of each occupation group, a direct numeric proxy for occupational
  segregation (Figure 3). Correlates −0.128 with the target and 0.519 with `female` itself.
- **`edu_occ_interaction`** — an education × occupation interaction term, motivated by the EDA finding that the
  sex × education ANOVA interaction is significant (gap size differs by education level). It is the single
  strongest numeric correlate of the target (r = 0.412) and ranked **#1** of 98 candidate features by both
  LassoCV and random-forest importance (Figure 5).

**Feature selection.** LassoCV (alpha = 0.00025) found only 10 of 98 features with near-zero coefficients, and none
of those were also near-zero under random-forest importance, so no features were dropped — the feature set is
not overly redundant for this problem. A VIF check flagged severe collinearity among the ~36 occupation/industry
dummies plus `occ_pct_female` (expected: `occ_pct_female` is close to a linear combination of them), but this
does not materially hurt tree-based models, which were ultimately used for the final predictions.

**Encoding/PCA comparison.** Three encodings of the occupation/industry block were compared by 5-fold CV R²: raw
one-hot dummies (R² = 0.4291), PCA to 27 components covering at least 90% variance (R² = 0.4269), and a compact
hand-built encoding (R² = 0.4158). Raw dummies won and were kept — PCA's compression cost more predictive signal
than it saved in dimensionality for this dataset size. **Final feature count: 98** (96 base + 2 engineered).

![Figure 5 — Education × occupation interaction is the strongest engineered predictor.](figures/GPG-005/GPG-005_fig2_edu_occ_interaction.png){width=60%}

# 6. Modeling

A simple weighted OLS baseline (GPG-006) on all 98 features, using the CPS survey weights for fitting and for
every reported metric, scored validation MAE 0.351 / RMSE 0.458 / R² 0.432 (`ln_realhrwage` units; 220,343 fitting
rows, 55,086 validation rows, stratified 80/20 split by `female`).

Four fixed, untuned regressors (GPG-007) were then trained on the identical features and split:

| Model | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|
| Linear regression (baseline) | 0.3512 | 0.4579 | 0.4319 |
| Decision tree (`max_depth=12`) | 0.3597 | 0.4693 | 0.4033 |
| Random forest (60 trees) | 0.3436 | 0.4502 | 0.4510 |
| Histogram gradient boosting | **0.3343** | **0.4384** | **0.4794** |

Histogram gradient boosting (HGB) was the clear winner — RMSE about 4.3% lower than the linear baseline — while
the single decision tree underperformed it. These were exploratory, fixed specifications; GPG-008 (Section 7)
owns tuning, overfitting review, and the one-time final test evaluation.

# 7. Model Evaluation and Tuning

Tuning effort focused on HGB, the GPG-007 winner, via a manual weighted-RMSE randomized search on k-fold CV taken
**inside** the existing training split — never touching the sealed test file. An initial wide search beat the
untuned HGB's validation RMSE (0.4355 vs. 0.4384) but tripled the train/validation overfitting gap (0.0114 vs.
0.0037). A second, narrower and more-regularized search (fewer leaves, a higher `min_samples_leaf` floor, stronger
L2, capped iterations) found `min_samples_leaf=50, max_leaf_nodes=31, max_iter=200, learning_rate=0.08,
l2_regularization=10.0`, which beat the untuned model on validation RMSE (0.4377 vs. 0.4384) while keeping the
overfitting gap close to the untuned model's (0.0055 vs. 0.0037) — a cleaner accuracy/overfitting tradeoff, so it
was selected as the final model.

| Model | Validation MAE | Validation RMSE | Validation R² | Overfitting gap (RMSE) |
|---|---:|---:|---:|---:|
| Linear regression | 0.3512 | 0.4579 | 0.4319 | −0.0022 |
| Decision tree | 0.3597 | 0.4693 | 0.4033 | 0.0096 |
| Random forest | 0.3436 | 0.4502 | 0.4510 | 0.0157 |
| HGB (untuned) | 0.3343 | 0.4384 | 0.4794 | 0.0037 |
| **HGB (tuned, selected)** | **0.3334** | **0.4377** | **0.4810** | **0.0055** |

The selected configuration was refit on the full existing training matrix (275,429 rows) and evaluated **exactly
once** on the sealed 68,858-row GPG-003 test file: weighted test **MAE 0.3329, RMSE 0.4370, R² 0.4800** — almost
identical to its validation numbers, and the test/train RMSE gap (0.0047) closely matches the earlier
validation/train gap (0.0055), evidence that hyperparameter selection did not overfit to the inner validation
split. An R² of 0.48 is in line with expectations for an individual-level wage regression on survey data: a large
share of wage variance comes from things CPS cannot observe (negotiation, firm-specific pay policy, unmeasured
skill), not from structure a better model could still capture.

# 8. Results and Conclusions

**Feature importance (RQ4).** Weighted permutation importance on the test set ranks `edu_occ_interaction`
overwhelmingly first (about 4× the next feature), followed by `female`, `age`, `occ_pct_female`, and usual weekly
hours — confirming the EDA's ANOVA ranking (education > occupation > sex) and GPG-005's own feature-engineering
results. Sex is the most important *non-interaction* feature, ranked above every individual region, occupation
and industry dummy. Splitting the importance computation by sex shows the ranking itself shifts: `age` is the #2
predictor for men (0.027) but only #4 for women (0.012) — wages rise more predictably with experience for men,
consistent with the EDA's experience-profile finding (Figure 2) — while hours worked and specific occupations
(e.g. healthcare) matter visibly more for predicting women's wages.

**Successful and incorrect predictions.** The model is essentially unbiased within every sex/education/year slice
(mean residual within ±0.011 log units against an MAE of ~0.33). Its worst errors cluster almost entirely at the
two ends of the winsorized target — workers clipped to the 99th-percentile cap are drastically under-predicted,
and workers near the 1st-percentile floor are drastically over-predicted, for both sexes about equally. This is
an expected consequence of winsorization (Section 3): typical demographic/occupational features look ordinary
for these workers, so the model cannot recover genuinely extreme pay from them. Its best predictions are
near-exact for common, well-represented feature combinations (e.g. a given education/occupation/hours/year
profile repeated thousands of times), where boosted-tree leaves converge on a precise group mean.

**Model-based gender gap decomposition.** Beyond GPG-004's linear OLS decomposition, the final HGB model supports
a nonlinear counterfactual: for each woman in the test set, flip `female` to 0, hold every other feature fixed,
and re-predict. This isolates the "pure sex effect" from the effect of men and women differing in other observed
characteristics.

| Quantity | Log units | % |
|---|---:|---:|
| Raw gap (test set, actual men − actual women) | 0.265 | 30.4% |
| Unexplained (sex-flip counterfactual) | 0.173 | 18.9% |
| Explained (differing observed characteristics) | 0.090 | — |
| Explained share of the model-predicted gap | — | 34.3% |

**RQ1 (size and trend).** Large and shrinking: the weighted geometric-mean hourly gap fell from 38.0% (1981) to
17.5% (2013), a steady linear decline (R² = 0.97). On the pooled 1981–2013 test set it is 30.4% in raw terms.

**RQ2 (share explained).** A minority of the gap is explained by observables under either method: ~13% under
linear OLS controls, ~34% under the nonlinear HGB counterfactual. The larger nonlinear figure is plausible, since
HGB can exploit the `edu_occ_interaction`/`occ_pct_female` nonlinearities that a linear model only partly
captures, but both methods agree that a clear majority of the gap remains unexplained by the observed features.

**RQ3 (sex remains significant).** Confirmed by three independent pieces of evidence: the OLS `female`
coefficient stays large and highly significant (p < 1e-300) after every control is added; `female` is the
model's #2 feature by permutation importance, above every individual occupation, industry and region dummy; and
the sex-flip counterfactual still leaves ~19 unexplained percentage points even with every other characteristic
held fixed.

**RQ4 (which features matter, and does this differ by sex).** Education × occupation dominates overall,
confirming the EDA ranking (education > occupation > sex). Yes, importance differs by sex: age/experience
predicts men's wages more strongly, while hours worked and specific occupations predict women's wages more
strongly.

## Limitations

1. R-squared of about 0.48 means more than half of wage variance is unexplained by any feature in this dataset — individual
   productivity, negotiation, firm-specific pay policy, job tenure, and career interruptions are simply not
   observed in CPS.
2. The target is winsorized, which is why the model's worst errors concentrate exactly at those two tails; real
   pay at the extremes is structurally unrecoverable from ordinary demographic/occupational features.
3. Both gap decompositions describe statistical association, not causation — they cannot distinguish
   discrimination from unobserved factors correlated with sex (negotiation behavior, career interruptions,
   self-selection into roles).
4. Occupation granularity is limited: the 13-group `adj_occ2name` field's 39%-sized "Other" catch-all likely
   understates the true explanatory power of occupation, and therefore understates the "explained" share in both
   decompositions.
5. At n ~ 344k, statistical significance is easy to achieve even for small effects; conclusions here rely on effect
   sizes (percentage gaps, eta-squared, permutation importance) rather than p-values alone.
6. The reserved test set was deliberately touched only once (after model selection), so the final test metrics
   come without a resampling-based confidence interval.

## Future improvements

1. **Finer occupation/industry coding** (full `occ1990` detailed codes instead of the 13-group `adj_occ2name`) to
   shrink the "Other" catch-all and better isolate occupational segregation's contribution to the gap.
2. **A dedicated causal decomposition method** (e.g. bootstrapped Oaxaca–Blinder, or a doubly-robust/causal-forest
   estimator) to put confidence intervals on the explained/unexplained split itself.
3. **Explicit year interactions** (e.g. year × sex terms) to test whether the *drivers* of the gap — not just its
   size — have shifted between 1981 and 2013, instead of pooling all years into one feature.
4. **Unobserved-heterogeneity features**, if a linkable dataset existed: job tenure, career interruptions, and
   firm size/sector pay scales — the single largest limitation (R² ceiling) is that CPS does not collect these at
   all.
5. **Quantile or distributional regression** instead of a single conditional-mean model, since the error analysis
   shows the worst errors concentrate at the tails of the wage distribution that a mean-squared-error objective is
   not designed to fit well.

# References

- Blau, F. D., & Kahn, L. M. (2017). The Gender Wage Gap: Extent, Trends, and Explanations. *Journal of Economic
  Literature*, 55(3), 789–865.
- fedesoriano. *Gender Pay Gap Dataset* [Data set]. Kaggle.
  <https://www.kaggle.com/datasets/fedesoriano/gender-pay-gap-dataset>
- Flood, S., King, M., Rodgers, R., Ruggles, S., Warren, J.R., & Westberry, M. (2023). *Integrated Public Use
  Microdata Series, Current Population Survey: Version 11.0* [IPUMS CPS]. Minneapolis, MN: IPUMS.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*,
  12, 2825–2830.

Full methodology, code, and generated results tables are in the project repository under `docs/`, `notebooks/`,
and `scripts/` (see `docs/GPG-001.md` through `docs/GPG-009.md` for the per-task write-ups this report
summarizes).
