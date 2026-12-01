# Experimental Results

This document records the metrics in the checked-in experiment artifacts. It describes one saved semi-synthetic run; it is not a claim of real-world validation or a guarantee that another run will reproduce the same values.

## Executive summary

The clearest result is an improvement in measured covariate balance after inverse probability weighting (IPW). The maximum absolute standardized mean difference (SMD) across the four propensity-model covariates fell from **0.5030 to 0.0962** (an approximately **80.9% reduction**).

That balance improvement did not translate into a uniform improvement in predictive metrics. Logistic regression's weighted-respondent F1 increased modestly with IPW training, while ROC AUC and PR AUC were slightly lower. The MLP performed worse with IPW training in the saved run. This illustrates why balance diagnostics and predictive performance should be evaluated separately.

## Weighting and response diagnostics

| Diagnostic | Saved result |
|---|---:|
| Simulated response rate | 32.18% |
| Respondents | 708 |
| Effective sample size (ESS) | 570.99 |
| ESS / respondent count | 80.65% |
| Maximum absolute SMD before IPW | 0.5030 |
| Maximum absolute SMD after IPW | 0.0962 |
| Estimated propensity range | 0.0964–0.8076 |
| Raw stabilized-weight range | 0.3985–3.0824 |
| Trimmed stabilized-weight range | 0.4381–2.5448 |

The SMD diagnostic compares the respondent weighted mean with the full simulated population mean for each propensity covariate (`Farm_Size_Acres`, `Education_Level`, `ph`, and `rainfall`). The reported maximum is the largest absolute SMD among those covariates. The ESS is calculated from the trimmed respondent weights.

## Cross-validated predictive performance

The tables show the mean and standard deviation across five folds. F1, precision, and recall use a probability threshold of 0.5 in the evaluation code. PR-AUC is average precision.

### Weighted respondent evaluation

Each fold's held-out respondents are evaluated using their IPW weights. The `*_ipw` models are trained with IPW sample weights; the `*_unweighted` models are trained without sample weights. Both model types are evaluated on the same weighted held-out respondent fold.

| Model | ROC AUC | PR-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Logistic Regression — IPW | 0.7728 ± 0.0724 | 0.7307 ± 0.0617 | 0.6434 ± 0.0735 | 0.7024 ± 0.0964 | 0.5981 ± 0.0818 |
| Logistic Regression — unweighted | 0.7749 ± 0.0728 | 0.7352 ± 0.0637 | 0.6313 ± 0.0690 | 0.7025 ± 0.0940 | 0.5769 ± 0.0722 |
| MLP — IPW | 0.6737 ± 0.1683 | 0.6449 ± 0.1614 | 0.5566 ± 0.1077 | 0.6489 ± 0.1676 | 0.5435 ± 0.1785 |
| MLP — unweighted | 0.7420 ± 0.0623 | 0.7018 ± 0.0535 | 0.6134 ± 0.0824 | 0.6848 ± 0.0437 | 0.5599 ± 0.1094 |

**Interpretation:** Logistic Regression's F1 increased from 0.6313 to 0.6434 with IPW training, while its ROC AUC and PR-AUC were marginally lower. The MLP's metrics were lower with IPW training in this run, with substantial fold-to-fold variability for the IPW MLP. These results do not support claiming that IPW improves predictive performance in general.

### Oracle population-fold evaluation (simulation only)

For this benchmark, each held-out respondent fold is combined with all simulated nonrespondents. The nonrespondent outcomes are known only because the data are simulated. They are not used for training and would not be observable in a real survey.

| Model | ROC AUC | PR-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Logistic Regression — IPW | 0.7189 ± 0.0092 | 0.6506 ± 0.0115 | 0.5191 ± 0.0157 | 0.6666 ± 0.0224 | 0.4254 ± 0.0178 |
| Logistic Regression — unweighted | 0.7189 ± 0.0087 | 0.6489 ± 0.0116 | 0.5100 ± 0.0149 | 0.6575 ± 0.0235 | 0.4169 ± 0.0177 |
| MLP — IPW | 0.6550 ± 0.0978 | 0.5873 ± 0.1018 | 0.4843 ± 0.0583 | 0.6164 ± 0.1215 | 0.4784 ± 0.2750 |
| MLP — unweighted | 0.6985 ± 0.0134 | 0.6270 ± 0.0076 | 0.5145 ± 0.0156 | 0.6235 ± 0.0232 | 0.4393 ± 0.0298 |

**Interpretation:** In this simulation benchmark, Logistic Regression achieved the same rounded ROC AUC with and without IPW training, with small differences in PR-AUC and F1. The unweighted MLP outperformed the IPW MLP on ROC AUC, PR-AUC, and F1. This reinforces the distinction between improving observed-covariate balance and improving predictive generalization.

## What the results support

- IPW substantially improved balance on the four measured auxiliary covariates in this simulated run.
- The trimmed weights retained an ESS equal to approximately 80.65% of the respondent count.
- Predictive effects differed by model family, metric, and evaluation domain.
- Logistic Regression was the stronger and more stable predictive model than the MLP in these saved results.

## What the results do not establish

- They do not establish that IPW will improve predictive performance on real survey data.
- They do not validate the simulated response mechanism against actual farmer survey response behavior.
- They do not establish robustness to missing-not-at-random (MNAR) selection, unmeasured confounding, or alternative simulation assumptions.
- They do not support causal claims about agricultural technology adoption.

## Reproducing and inspecting the results

From the repository root, install the project and run:

```bash
python -m pip install -e ".[dev]"
fieldsignal
```

The first run downloads and caches the public agricultural source CSV, so internet access is needed unless the data file is already cached. The default experiment writes the following artifacts to `artifacts/`:

- `cv_metrics_summary.csv` — cross-validation means and standard deviations.
- `fold_metrics.csv` — fold-level metrics.
- `diagnostics.json` — response, propensity, weight, ESS, and SMD diagnostics.
- `ipw_weights.csv` — respondent weights.
- `diagnostic_plots.png` — simulated-nonrespondent calibration curves and weight distribution.

The values documented above are the values in the checked-in artifacts. Re-running with a different seed, data version, or dependency environment may produce different results.
