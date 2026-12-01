# FieldSignal
### Measuring survey selection bias with propensity weighting and machine learning

FieldSignal is an end-to-end applied machine learning experiment that studies how survey non-response can distort population-level prediction. It builds a reproducible semi-synthetic farmer-survey population from public agricultural covariates, estimates response propensities, constructs stabilized inverse probability weights (IPW), and compares weighted and unweighted predictive models.

The central question is not simply whether a model can predict adoption willingness. It is whether models trained on survey respondents represent the wider target population when response is selective.

> **Scope:** This is a simulation study, not a deployed agricultural recommendation system or an analysis of real farmer survey responses. Farmer attributes, response indicators, adoption outcomes, and qualitative feedback are simulated.

## Results at a glance

The checked-in experiment artifacts report the following results for the default random seed and five-fold evaluation:

| Diagnostic | Result |
|---|---:|
| Simulated population response rate | 32.2% |
| Respondents used for weighting | 708 |
| Effective sample size after trimming | 571 |
| Effective sample size / respondent count | 0.806 |
| Maximum absolute standardized mean difference, before IPW | 0.503 |
| Maximum absolute standardized mean difference, after IPW | 0.096 |

IPW reduced the maximum absolute standardized mean difference across the modeled response covariates from **0.503 to 0.096** in this run, indicating improved measured covariate balance.

Predictive performance did **not** improve uniformly with IPW. For example, in the simulated oracle-population evaluation, logistic regression ROC AUC was 0.7189 for the IPW model and 0.7189 for the unweighted model. The result is useful: better balance on observed covariates does not automatically guarantee better predictive performance on every metric or model family.

These figures are outputs from the included run artifacts, not universal performance guarantees. Re-running with a different seed or dependency versions may produce different results.

## Detailed experimental results

The checked-in run includes cross-validated model comparisons and weighting diagnostics. See **[RESULTS.md](RESULTS.md)** for the full metric tables, interpretation, and simulation-specific caveats.

## What the project does

1. **Loads public agricultural covariates.** Uses the `N`, `P`, `K`, `ph`, and `rainfall` columns from the Crop Recommendation dataset hosted by the Harvestify repository.
2. **Creates a semi-synthetic population.** Simulates farm size, education, trust, adoption willingness, response propensity, survey response, and respondent-only qualitative feedback.
3. **Introduces selection through non-response.** The simulated response mechanism is missing at random (MAR) by construction: response depends on observed auxiliary covariates.
4. **Estimates response propensities.** Uses a calibrated random forest with out-of-fold predictions to estimate each population member's probability of responding.
5. **Constructs stabilized IPW weights.** Stabilizes respondent weights, clips propensity estimates to avoid numerical extremes, and trims weight tails.
6. **Checks weighting diagnostics.** Reports standardized mean differences (SMDs), effective sample size (ESS), response rates, and propensity/weight ranges.
7. **Compares predictive models.** Evaluates a dummy baseline, logistic regression, and a multilayer perceptron (MLP), each with and without IPW training weights.
8. **Evaluates beyond the respondent sample.** Uses simulated nonrespondent outcomes only for an explicitly labeled oracle benchmark; these labels are never used to train the models.
9. **Saves reproducible outputs.** Exports fold-level metrics, summary metrics, weights, diagnostics, and calibration/weight-distribution plots.

## Methodology

### Population and response simulation

The source dataset supplies agronomic variables. Additional farmer and survey variables and both outcome and response processes are generated synthetically. The response indicator is sampled from a probability model based on observed auxiliary covariates, creating a controlled MAR selection mechanism.

### Propensity estimation and weighting

A calibrated random forest estimates \(P(R=1 \mid X)\), where \(R\) denotes survey response and \(X\) contains the auxiliary response covariates. The model uses stratified cross-fitting so each estimated propensity is generated out of fold.

For respondents, the stabilized weight is:

\[
w_i = \frac{P(R=1)}{\widehat{P}(R_i=1 \mid X_i)}
\]

Estimated propensities are bounded, and the resulting weights are trimmed at configurable quantiles. The project reports ESS and pre/post-weighting SMDs so the impact and trade-offs of weighting can be inspected rather than assumed.

### Predictive evaluation

The model pipelines perform numeric imputation/scaling and text cleaning, TF-IDF vectorization, dimensionality reduction, and classification. Preprocessing is fit inside each training fold to avoid fitting transformations on held-out rows.

Two evaluation domains are reported:

- **Weighted respondents:** held-out respondents are evaluated with their IPW weights.
- **Oracle population fold:** the held-out respondent fold is combined with all simulated nonrespondents. This is possible only because the simulation exposes outcomes that would be unknown in a real survey. It is a simulation benchmark, not a deployable evaluation procedure.

## Project structure

```text
fieldsignal/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── src/
│   └── fieldsignal/
│       ├── config.py
│       ├── data_simulation.py
│       ├── evaluate.py
│       ├── pipeline.py
│       ├── propensity.py
│       └── train.py
├── tests/
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   └── 02_experiment_analysis.ipynb
├── artifacts/
│   ├── cv_metrics_summary.csv
│   ├── diagnostics.json
│   ├── diagnostic_plots.png
│   ├── fold_metrics.csv
│   └── ipw_weights.csv
├── data/
│   └── raw/                 # downloaded and cached on first run
└── reports/
```

## Setup

Python 3.10 or newer is required. On Ubuntu/Linux:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git build-essential

git clone https://github.com/<YOUR_GITHUB_USERNAME>/fieldsignal.git
cd fieldsignal

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The project uses a `src/` package layout and an editable install so the `fieldsignal` command and notebook imports resolve consistently.

## Run the experiment

From the repository root, with the virtual environment activated:

```bash
fieldsignal
```

Or run the module directly:

```bash
python -m fieldsignal.train
```

Optional arguments:

```bash
fieldsignal --seed 123 --splits 5 --output-dir artifacts
```

The first run downloads the source CSV and caches it under `data/raw/`. Subsequent runs use the cached copy. An internet connection is therefore required for the first run unless you provide the source file at that path.

## Explore the notebooks

```bash
jupyter lab
```

Run the notebooks in order:

1. `notebooks/01_exploratory_analysis.ipynb` — source data, simulated population, missingness, response patterns, and exploratory plots.
2. `notebooks/02_experiment_analysis.ipynb` — propensity estimation, weighting diagnostics, and cross-validated model comparisons.

## Tests

Install the development dependencies, then run:

```bash
pytest
```

The tests use a small in-memory fixture and do not need to download the source dataset.

## Generated artifacts

The default output directory is `artifacts/`.

| Artifact | Description |
|---|---|
| `cv_metrics_summary.csv` | Mean and standard deviation of metrics by model and evaluation domain |
| `fold_metrics.csv` | Fold-level ROC AUC, PR AUC, F1, precision, recall, Brier score, and log loss |
| `diagnostics.json` | Response rate, propensity/weight ranges, ESS, and covariate balance summary |
| `ipw_weights.csv` | Stabilized, trimmed weights indexed to respondent rows |
| `diagnostic_plots.png` | Calibration curves on simulated nonrespondents and the IPW weight distribution |

## Assumptions and limitations

- **Semi-synthetic data:** only selected agronomic covariates come from the public source. Farmer characteristics, survey responses, adoption outcomes, and feedback are simulated.
- **MAR is imposed by design:** real-world non-response may be missing not at random (MNAR). IPW based only on observed covariates cannot generally correct unobserved selection.
- **Positivity/overlap matters:** groups need a non-zero chance of responding. Bounding propensities and trimming weights can stabilize estimates but do not prove overlap.
- **Weight trimming trades variance for potential bias:** the thresholds are modeling choices and should be examined in sensitivity analyses.
- **Oracle labels are unavailable in practice:** the nonrespondent outcomes are used only for simulation benchmarking and never for model fitting.
- **Balance is not predictive superiority:** improved SMDs do not guarantee improved ROC AUC, PR AUC, calibration, or downstream decisions.
- **No causal claim:** the experiment studies selection, weighting, and predictive evaluation. It does not estimate the causal effect of agricultural technology adoption.

## Data source

The base covariates are loaded from the [Crop Recommendation dataset in the Harvestify repository](https://github.com/Gladiator07/Harvestify). The CSV is downloaded at runtime rather than committed to this repository. Review the upstream repository's license and dataset terms before redistributing the data.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
