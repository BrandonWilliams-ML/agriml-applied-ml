"""Cross-fitted response propensity estimation and IPW diagnostics."""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

PROPENSITY_FEATURES = ["Farm_Size_Acres", "Education_Level", "ph", "rainfall"]


@dataclass
class IPWDiagnostics:
    response_rate: float
    raw_weight_min: float
    raw_weight_max: float
    trimmed_weight_min: float
    trimmed_weight_max: float
    effective_sample_size: float
    respondent_count: int
    ess_ratio: float
    max_abs_smd_before: float
    max_abs_smd_after: float
    propensity_min: float
    propensity_max: float

    def to_dict(self):
        return asdict(self)


def compute_smd(population, covariates, weights=None):
    """Absolute SMDs: respondent weighted means versus full-population means."""
    respondents = population.loc[population["Responded"].eq(1)]
    if weights is not None and len(weights) != len(respondents):
        raise ValueError("weights must have one value per respondent")
    result = {}
    for col in covariates:
        all_values = population[col].astype(float)
        fill = float(all_values.median())
        pop_values = all_values.fillna(fill).to_numpy()
        resp_values = respondents[col].astype(float).fillna(fill).to_numpy()
        pop_mean = float(np.mean(pop_values))
        pop_sd = float(np.std(pop_values, ddof=1))
        resp_mean = float(
            np.mean(resp_values) if weights is None
            else np.average(resp_values, weights=np.asarray(weights))
        )
        result[col] = abs(resp_mean - pop_mean) / (pop_sd + 1e-12)
    return result


def estimate_stabilized_ipw(
    population,
    clip_quantiles=(.01, .99),
    propensity_bounds=(.02, .98),
    seed=42,
):
    """Estimate out-of-fold P(response|X), then stabilized and trimmed respondent IPW.

    Full-population auxiliary covariates are available because this is a simulation.
    This is not a guarantee that equivalent data are available in deployment.
    """
    low_q, high_q = clip_quantiles
    if not 0 <= low_q < high_q <= 1:
        raise ValueError("clip_quantiles must satisfy 0 <= low < high <= 1")
    lower, upper = propensity_bounds
    if not 0 < lower < upper < 1:
        raise ValueError("propensity bounds must lie strictly between 0 and 1")

    X = population[PROPENSITY_FEATURES]
    y = population["Responded"].astype(int).to_numpy()
    if np.bincount(y, minlength=2).min() < 5:
        raise ValueError("Need at least five observations in each response class.")

    forest = RandomForestClassifier(
        n_estimators=200, max_depth=6, min_samples_leaf=15,
        random_state=seed, n_jobs=-1,
    )
    calibrated = CalibratedClassifierCV(estimator=forest, method="sigmoid", cv=3)
    estimator = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("calibrator", calibrated),
    ])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    predicted = cross_val_predict(
        estimator, X, y, cv=folds, method="predict_proba", n_jobs=-1
    )[:, 1]
    predicted = np.clip(predicted, lower, upper)

    respondent_mask = y == 1
    response_rate = float(y.mean())
    raw = response_rate / predicted[respondent_mask]
    q_low, q_high = np.quantile(raw, [low_q, high_q])
    trimmed = np.clip(raw, q_low, q_high)
    ess = float(trimmed.sum() ** 2 / np.square(trimmed).sum())

    weights = pd.Series(
        trimmed, index=population.index[respondent_mask], name="IPW_Weight"
    )
    before = compute_smd(population, PROPENSITY_FEATURES)
    after = compute_smd(population, PROPENSITY_FEATURES, trimmed)
    diagnostics = IPWDiagnostics(
        response_rate=response_rate,
        raw_weight_min=float(raw.min()),
        raw_weight_max=float(raw.max()),
        trimmed_weight_min=float(trimmed.min()),
        trimmed_weight_max=float(trimmed.max()),
        effective_sample_size=ess,
        respondent_count=int(respondent_mask.sum()),
        ess_ratio=ess / int(respondent_mask.sum()),
        max_abs_smd_before=max(before.values()),
        max_abs_smd_after=max(after.values()),
        propensity_min=float(predicted.min()),
        propensity_max=float(predicted.max()),
    )
    propensity_series = pd.Series(
        predicted, index=population.index, name="Estimated_Propensity"
    )
    return weights, diagnostics, propensity_series
