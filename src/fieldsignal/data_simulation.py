"""Semi-synthetic agricultural population and survey non-response generator."""
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.special import expit

DATA_URL = (
    "https://raw.githubusercontent.com/Gladiator07/Harvestify/"
    "refs/heads/master/Data-processed/crop_recommendation.csv"
)
REQUIRED_BASE_COLUMNS = ["N", "P", "K", "ph", "rainfall"]


def load_or_fetch_base_data(cache_path=Path("data/raw/crop_recommendation.csv")):
    """Load cached source data or download it once."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        frame = pd.read_csv(cache_path)
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(DATA_URL, timeout=30) as response:
            frame = pd.read_csv(response)
        frame.to_csv(cache_path, index=False)
    missing = sorted(set(REQUIRED_BASE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Base dataset is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Base dataset is empty.")
    return frame


def generate_survey_population(seed=42, base_df=None):
    """Generate a reproducible population; response is MAR by construction."""
    rng = np.random.default_rng(seed)
    df = (load_or_fetch_base_data() if base_df is None else base_df.copy()).reset_index(drop=True)
    missing = sorted(set(REQUIRED_BASE_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"base_df is missing required columns: {missing}")
    n = len(df)

    df["Farm_Size_Acres"] = rng.gamma(2.0, 15.0, n)
    df["Education_Level"] = rng.choice([1, 2, 3, 4, 5], n, p=[.15, .25, .30, .20, .10])
    df["Trust_Score_Likert"] = rng.choice([1, 2, 3, 4, 5], n, p=[.12, .22, .34, .20, .12])
    item_missing = rng.random(n) < .05
    df.loc[item_missing, "Trust_Score_Likert"] = np.nan

    trust = df["Trust_Score_Likert"].fillna(3.0)
    rain_sd = df["rainfall"].std(ddof=0) or 1.0
    z_rain = (df["rainfall"] - df["rainfall"].mean()) / rain_sd
    z_size = (np.log1p(df["Farm_Size_Acres"]) - 3.0) / .8
    z_ph = -np.abs(df["ph"] - 6.5)

    adoption_logit = (
        -.4 + .85*z_rain + .65*(trust-3) + .90*z_size
        + .35*z_ph + .25*(df["Education_Level"]-3)
        + rng.normal(0, .6, n)
    )
    df["True_Adoption_Prob"] = expit(adoption_logit)
    df["Adoption_Willingness"] = rng.binomial(1, df["True_Adoption_Prob"])

    # Text is generated from observed covariates, never from target or true outcome probability.
    positive = [
        "Interested in soil building and long term yield stability.",
        "Open to cover crops if starter seeds and training are available.",
        "Interested in irrigation options to manage dry spells.",
    ]
    cost = [
        "Equipment and seed costs are difficult for a small farm to afford.",
        "Cannot risk capital without affordable financing support.",
        "Labor requirements and market access are major concerns.",
    ]
    training = [
        "Would like practical training before changing farming methods.",
        "Need local demonstrations and advice suited to rainfall patterns.",
        "Would discuss new methods with a trusted extension officer.",
    ]
    feedback = []
    for size, education, trust_score in zip(
        df["Farm_Size_Acres"], df["Education_Level"], trust
    ):
        choices = cost if size < 15 else (
            positive if education >= 4 and trust_score >= 3 else training
        )
        feedback.append(rng.choice(choices))
    df["Qualitative_Feedback"] = feedback

    # MAR: response depends only on fully observed auxiliary covariates.
    response_logit = (
        -1.2 + 1.15*z_size + .30*(df["Education_Level"]-3)
        + .15*(df["ph"]-6.5)
    )
    df["True_Propensity"] = expit(response_logit)
    df["Responded"] = rng.binomial(1, df["True_Propensity"])

    # These fields are survey-only and are unavailable for nonrespondents.
    nonresponse = df["Responded"].eq(0)
    df.loc[nonresponse, "Trust_Score_Likert"] = np.nan
    df.loc[nonresponse, "Qualitative_Feedback"] = np.nan
    return df
