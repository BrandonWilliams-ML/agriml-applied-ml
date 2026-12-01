"""Cross-validated predictive evaluation and experiment artifact generation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from fieldsignal.pipeline import FEATURE_COLS, build_models
from fieldsignal.propensity import IPWDiagnostics


def classification_metrics(y_true, probabilities, sample_weight=None, threshold=.5):
    y_pred = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities, sample_weight=sample_weight)),
        "pr_auc": float(average_precision_score(y_true, probabilities, sample_weight=sample_weight)),
        "f1": float(f1_score(y_true, y_pred, sample_weight=sample_weight, zero_division=0)),
        "precision": float(precision_score(
            y_true, y_pred, sample_weight=sample_weight, zero_division=0
        )),
        "recall": float(recall_score(
            y_true, y_pred, sample_weight=sample_weight, zero_division=0
        )),
        "brier_score": float(brier_score_loss(
            y_true, probabilities, sample_weight=sample_weight
        )),
        "log_loss": float(log_loss(
            y_true, probabilities, sample_weight=sample_weight, labels=[0, 1]
        )),
    }


def run_cross_validated_evaluation(population, ipw_weights, n_splits=5, seed=42):
    """Fit on respondent folds and evaluate held-out respondents plus oracle nonrespondents.

    Nonrespondent labels are used only for simulation evaluation, never for training.
    """
    respondents = population.loc[population["Responded"].eq(1)].copy()
    nonrespondents = population.loc[population["Responded"].eq(0)].copy()
    ipw_weights = ipw_weights.reindex(respondents.index)
    if ipw_weights.isna().any():
        raise ValueError("IPW weights do not align with respondent rows.")
    respondents["IPW_Weight"] = ipw_weights.to_numpy()

    y = respondents["Adoption_Willingness"].astype(int)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    records = []
    nonresponse_predictions = {
        name: [] for name in build_models(seed)
    }

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(respondents, y), start=1):
        train = respondents.iloc[train_idx]
        valid = respondents.iloc[valid_idx]
        X_train = train[FEATURE_COLS]
        y_train = train["Adoption_Willingness"].to_numpy()
        train_w = train["IPW_Weight"].to_numpy()
        X_valid = valid[FEATURE_COLS]
        y_valid = valid["Adoption_Willingness"].to_numpy()
        valid_w = valid["IPW_Weight"].to_numpy()

        # Oracle benchmark: validation respondents + all nonrespondents.
        oracle = pd.concat([valid, nonrespondents], axis=0)
        X_oracle = oracle[FEATURE_COLS]
        y_oracle = oracle["Adoption_Willingness"].astype(int).to_numpy()

        for name, model in build_models(seed + fold).items():
            if name.endswith("_ipw"):
                model.fit(X_train, y_train, classifier__sample_weight=train_w)
            else:
                model.fit(X_train, y_train)

            p_valid = model.predict_proba(X_valid)[:, 1]
            records.append({
                "fold": fold,
                "model": name,
                "evaluation_domain": "weighted_respondents",
                **classification_metrics(y_valid, p_valid, sample_weight=valid_w),
            })

            p_oracle = model.predict_proba(X_oracle)[:, 1]
            records.append({
                "fold": fold,
                "model": name,
                "evaluation_domain": "oracle_population_fold",
                **classification_metrics(y_oracle, p_oracle),
            })
            nonresponse_predictions[name].append(
                model.predict_proba(nonrespondents[FEATURE_COLS])[:, 1]
            )

    fold_results = pd.DataFrame(records)
    metric_cols = [
        "roc_auc", "pr_auc", "f1", "precision", "recall", "brier_score", "log_loss"
    ]
    summary = fold_results.groupby(["evaluation_domain", "model"])[metric_cols].agg(
        ["mean", "std"]
    ).round(4)
    extras = {
        "fold_results": fold_results,
        "nonrespondent_probabilities": {
            name: np.mean(values, axis=0)
            for name, values in nonresponse_predictions.items()
        },
        "nonrespondent_labels": nonrespondents["Adoption_Willingness"].to_numpy(),
    }
    return summary, extras


def save_artifacts(summary, diagnostics, extras, ipw_weights, output_dir=Path("artifacts")):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "cv_metrics_summary.csv")
    extras["fold_results"].to_csv(output_dir / "fold_metrics.csv", index=False)
    ipw_weights.to_csv(output_dir / "ipw_weights.csv", header=True)
    with (output_dir / "diagnostics.json").open("w") as handle:
        json.dump(diagnostics.to_dict(), handle, indent=2)

    labels = extras["nonrespondent_labels"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name in ["logistic_unweighted", "logistic_ipw", "mlp_unweighted", "mlp_ipw"]:
        probabilities = extras["nonrespondent_probabilities"][name]
        if len(np.unique(labels)) == 2:
            observed, predicted = calibration_curve(labels, probabilities, n_bins=8)
            axes[0].plot(predicted, observed, marker="o", label=name)
    axes[0].plot([0, 1], [0, 1], linestyle="--", label="ideal")
    axes[0].set(
        title="Calibration on simulated nonrespondents",
        xlabel="Mean predicted probability",
        ylabel="Observed adoption fraction",
    )
    axes[0].legend(fontsize=8)

    axes[1].hist(ipw_weights.to_numpy(), bins=30, edgecolor="white")
    axes[1].set(
        title=f"Trimmed stabilized IPW (ESS ratio={diagnostics.ess_ratio:.2f})",
        xlabel="Weight",
        ylabel="Respondent count",
    )
    fig.tight_layout()
    fig.savefig(output_dir / "diagnostic_plots.png", dpi=160)
    plt.close(fig)
