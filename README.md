### An Applied Machine Learning Study of Survey Selection Bias and Population-Level Prediction

This project investigates how survey non-response introduces selection bias into predictive modeling and whether inverse probability weighting (IPW) can improve the representation of an underlying population.

The project builds a semi-synthetic agricultural survey population, estimates survey response propensities, constructs stabilized IPW weights, and evaluates weighted versus unweighted machine learning models.

Rather than optimizing predictive performance alone, this project examines an important statistical learning question:

**Can a model trained on survey respondents generalize to the wider population when participation is selective?**

> **Project scope:** This is a reproducible semi-synthetic simulation study. Agricultural source covariates are obtained from a public dataset; farmer characteristics, survey responses, adoption outcomes, and qualitative feedback are simulated.

---

## Key Results

The saved experiment produced the following results:

| Evaluation | Result |
|---|---:|
| Simulated survey response rate | 32.18% |
| Number of respondents | 708 |
| Effective sample size after IPW | 570.99 |
| ESS / respondent count | 80.65% |
| Maximum absolute SMD before IPW | 0.503 |
| Maximum absolute SMD after IPW | 0.096 |

**An approximately 80.9% reduction in maximum absolute standardized mean difference** was achieved through inverse probability weighting.

However, improved covariate balance did not consistently translate into improved predictive performance. This distinction is an important finding of the experiment.

See [RESULTS.md](RESULTS.md) for the complete cross-validation metrics, weighting diagnostics, and interpretation.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python 3.10+ |
| Machine Learning | scikit-learn |
| Data Processing | NumPy, pandas, SciPy |
| Feature Engineering | TF-IDF, Truncated SVD |
| Modeling | Logistic Regression, Random Forest, MLP |
| Statistical Methods | Propensity Scores, IPW, SMD, ESS |
| Visualization | Matplotlib |
| Experimentation | JupyterLab |
| Testing | pytest |
| Code Quality | Ruff |
| Packaging | setuptools, pip |

## Project Architecture

The experiment follows an end-to-end machine learning workflow:

1. **Data acquisition:** Load agricultural covariates from a public crop recommendation dataset.
2. **Population simulation:** Generate synthetic farmer characteristics, adoption outcomes, survey response indicators, and qualitative feedback.
3. **Selection modeling:** Simulate non-response based on observed auxiliary covariates.
4. **Propensity estimation:** Estimate response probabilities using calibrated Random Forest models and stratified cross-fitting.
5. **Weight construction:** Calculate stabilized inverse probability weights, bound propensity estimates, and trim extreme weights.
6. **Diagnostic evaluation:** Measure standardized mean differences, effective sample size, and propensity and weight distributions.
7. **Predictive modeling:** Train and compare Logistic Regression and Multilayer Perceptron classifiers with and without IPW training weights.
8. **Model evaluation:** Compare performance using stratified five-fold cross-validation across weighted respondent and simulated oracle population evaluation domains.

## Methodology

### 1. Semi-Synthetic Population Generation

The project uses agricultural features from the public Crop Recommendation dataset:

- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Soil pH
- Rainfall

Additional farmer and survey characteristics are generated synthetically, including farm size, education level, trust scores, adoption willingness, and qualitative feedback.

The response mechanism is simulated under a Missing At Random (MAR) assumption based on observed auxiliary covariates.

### 2. Propensity Score Estimation

A calibrated Random Forest estimates the probability of survey participation:

`P(Response = 1 | X)`

Stratified five-fold cross-fitting generates out-of-fold propensity estimates to reduce overly optimistic in-sample predictions.

### 3. Inverse Probability Weighting

Stabilized inverse probability weights are calculated for survey respondents:

`Weight = P(Response = 1) / P(Response = 1 | X)`

Propensity estimates are bounded, and extreme weights are trimmed to reduce variance.

Weighting effectiveness is assessed using:

- Standardized Mean Differences (SMD)
- Effective Sample Size (ESS)
- Propensity score distributions
- Weight distributions

### 4. Feature Engineering and Model Development

The predictive pipeline combines numerical and text-based features.

**Numerical preprocessing:**
- Median imputation
- Standard scaling

**Text preprocessing:**
- Missing text handling
- TF-IDF vectorization
- Truncated Singular Value Decomposition
- Standard scaling

The project evaluates:

- Dummy Classifier baseline
- Logistic Regression
- Multilayer Perceptron (MLP)

Preprocessing is fitted within each training fold to prevent information leakage from held-out observations.

### 5. Model Evaluation

Models are evaluated using five-fold stratified cross-validation.

Evaluation metrics include:

- ROC-AUC
- PR-AUC
- F1 Score
- Precision
- Recall
- Brier Score
- Log Loss

Two evaluation domains are considered:

**Weighted Respondents:** Evaluates held-out respondents using their IPW evaluation weights.

**Oracle Population Evaluation:** Combines held-out respondents with simulated nonrespondents. This provides a population-level benchmark possible only because the simulation exposes outcomes that would otherwise be unknown.

---

## Repository Structure

```text
agriml-applied-ml/
│
├── artifacts/
│   ├── cv_metrics_summary.csv
│   ├── diagnostics.json
│   ├── diagnostic_plots.png
│   ├── fold_metrics.csv
│   └── ipw_weights.csv
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   └── 02_experiment_analysis.ipynb
│
├── reports/
│   └── figures/
│
├── src/
│   └── fieldsignal/
│       ├── __init__.py
│       ├── config.py
│       ├── data_simulation.py
│       ├── evaluate.py
│       ├── pipeline.py
│       ├── propensity.py
│       └── train.py
│
├── tests/
│   ├── conftest.py
│   ├── test_data_simulation.py
│   ├── test_pipeline.py
│   └── test_propensity.py
│
├── .gitignore
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── README.md
└── RESULTS.md
```

## Installation and Setup

### Prerequisites

- Python 3.10 or newer
- Git
- Ubuntu/Linux or another compatible Python environment

### Clone the repository

```bash
git clone https://github.com/BrandonWilliams-ML/agriml-applied-ml.git

cd agriml-applied-ml
```

### Create a virtual environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -e ".[dev]"
```

## Running the Experiment

Run the complete experiment from the repository root:

```bash
fieldsignal
```

Alternatively:

```bash
python -m fieldsignal.train
```

Optional configuration:

```bash
fieldsignal --seed 123 --splits 5 --output-dir artifacts
```

The first execution downloads and caches the agricultural source dataset under `data/raw/`. Internet access is required for the initial download.

## Exploring the Notebooks

Launch JupyterLab:

```bash
jupyter lab
```

Run the notebooks in order:

| Notebook | Description |
|---|---|
| `01_exploratory_analysis.ipynb` | Exploratory analysis of agricultural source data, simulated population, response patterns, and missingness |
| `02_experiment_analysis.ipynb` | Propensity estimation, IPW diagnostics, covariate balance, and predictive model comparisons |

## Running Tests

Execute the automated test suite:

```bash
pytest -v
```

The current test suite contains six tests covering data simulation, model pipeline behavior, and propensity estimation.

## Experimental Results and Visualizations

The experiment generates the following outputs:

| Artifact | Purpose |
|---|---|
| `cv_metrics_summary.csv` | Cross-validation performance summaries |
| `fold_metrics.csv` | Individual fold evaluation metrics |
| `diagnostics.json` | Propensity, weighting, ESS, and covariate balance diagnostics |
| `ipw_weights.csv` | Stabilized and trimmed respondent weights |
| `diagnostic_plots.png` | Calibration and weighting diagnostic plots |

See [RESULTS.md](RESULTS.md) for detailed metric comparisons and experimental interpretation.

![FieldSignal experimental diagnostic plots](artifacts/diagnostic_plots.png)

## Limitations and Assumptions

- **Semi-synthetic data:** Farmer characteristics, survey response, adoption outcomes, and feedback are simulated.
- **MAR assumption:** The response mechanism is Missing At Random by construction. Real-world non-response may involve unobserved factors.
- **Positivity:** IPW requires adequate response probability across relevant population groups.
- **Weight trimming:** Reduces extreme weights but introduces a bias-variance trade-off.
- **Oracle evaluation:** Nonrespondent outcomes are available only because the experiment is simulated.
- **Predictive performance:** Improved covariate balance does not guarantee improved predictive performance.
- **Causal inference:** This project does not establish causal effects of agricultural adoption.

## Data Source

Agricultural covariates are obtained from the [Crop Recommendation dataset](https://github.com/Gladiator07/Harvestify).

The source CSV is downloaded at runtime and is not included in this repository. Refer to the upstream repository for dataset licensing and usage terms.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

---

**Author:** [BrandonWilliams-ML](https://github.com/BrandonWilliams-ML)

**Repository:** [agriml-applied-ml](https://github.com/BrandonWilliams-ML/agriml-applied-ml)
