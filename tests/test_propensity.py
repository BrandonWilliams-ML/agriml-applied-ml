from fieldsignal.data_simulation import generate_survey_population
from fieldsignal.propensity import estimate_stabilized_ipw


def test_ipw_weights_are_positive_and_aligned(base_data):
    pop = generate_survey_population(seed=14, base_df=base_data)
    weights, diagnostics, propensities = estimate_stabilized_ipw(pop, seed=14)
    respondent_mask = pop["Responded"].eq(1)
    assert weights.index.equals(pop.index[respondent_mask])
    assert (weights > 0).all()
    assert propensities.index.equals(pop.index)
    assert propensities.between(.02, .98).all()
    assert diagnostics.effective_sample_size > 0
    assert 0 < diagnostics.ess_ratio <= 1.000001
