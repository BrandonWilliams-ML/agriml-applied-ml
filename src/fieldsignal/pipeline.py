"""Fold-fitted preprocessing and tabular + text classifiers."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

NUMERIC_FEATURES = [
    "N", "P", "K", "ph", "rainfall", "Farm_Size_Acres",
    "Education_Level", "Trust_Score_Likert",
]
TEXT_FEATURE = "Qualitative_Feedback"
FEATURE_COLS = NUMERIC_FEATURES + [TEXT_FEATURE]


def clean_text(values):
    """Convert a one-column text array to non-null strings."""
    return pd.Series(np.asarray(values).reshape(-1)).fillna("").astype(str).tolist()


def build_preprocessor(seed=42):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    text = Pipeline([
        ("cleaner", FunctionTransformer(clean_text, validate=False)),
        ("tfidf", TfidfVectorizer(
            max_features=100, stop_words="english", ngram_range=(1, 2)
        )),
        ("svd", TruncatedSVD(n_components=5, random_state=seed)),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer(
        [("num", numeric, NUMERIC_FEATURES), ("txt", text, TEXT_FEATURE)],
        remainder="drop",
    )


def build_models(seed=42):
    def wrap(estimator):
        return Pipeline([
            ("preprocessor", build_preprocessor(seed)),
            ("classifier", estimator),
        ])
    return {
        "dummy_baseline": wrap(DummyClassifier(strategy="prior")),
        "logistic_unweighted": wrap(
            LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        ),
        "logistic_ipw": wrap(
            LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        ),
        "mlp_unweighted": wrap(MLPClassifier(
            hidden_layer_sizes=(32, 16), alpha=.1, max_iter=500,
            early_stopping=True, validation_fraction=.15, random_state=seed,
        )),
        "mlp_ipw": wrap(MLPClassifier(
            hidden_layer_sizes=(32, 16), alpha=.1, max_iter=500,
            early_stopping=True, validation_fraction=.15, random_state=seed,
        )),
    }
