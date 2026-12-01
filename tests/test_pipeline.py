import numpy as np
from fieldsignal.data_simulation import generate_survey_population
from fieldsignal.pipeline import FEATURE_COLS, build_models


def test_model_registry():
    assert set(build_models()) == {
        "dummy_baseline", "logistic_unweighted", "logistic_ipw",
        "mlp_unweighted", "mlp_ipw",
    }


def test_logistic_pipeline_fits_with_missing_text_and_numeric(base_data):
    pop = generate_survey_population(seed=15, base_df=base_data)
    respondents = pop.loc[pop["Responded"].eq(1)]
    X = respondents[FEATURE_COLS]
    y = respondents["Adoption_Willingness"].to_numpy()
    model = build_models(seed=15)["logistic_unweighted"]
    model.fit(X, y)
    probabilities = model.predict_proba(X.iloc[:10])[:, 1]
    assert probabilities.shape == (10,)
    assert np.isfinite(probabilities).all()
