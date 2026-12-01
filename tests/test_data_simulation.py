from fieldsignal.data_simulation import generate_survey_population


def test_generation_is_reproducible(base_data):
    a = generate_survey_population(seed=11, base_df=base_data)
    b = generate_survey_population(seed=11, base_df=base_data)
    assert a.equals(b)


def test_generated_fields_and_response_groups(base_data):
    frame = generate_survey_population(seed=12, base_df=base_data)
    required = {
        "Farm_Size_Acres", "Education_Level", "Trust_Score_Likert",
        "True_Adoption_Prob", "Adoption_Willingness", "True_Propensity",
        "Responded", "Qualitative_Feedback",
    }
    assert required.issubset(frame.columns)
    assert set(frame["Responded"].unique()) == {0, 1}
    assert frame["True_Adoption_Prob"].between(0, 1).all()
    assert frame["True_Propensity"].between(0, 1).all()


def test_nonrespondents_have_no_survey_only_fields(base_data):
    frame = generate_survey_population(seed=13, base_df=base_data)
    nr = frame["Responded"].eq(0)
    assert frame.loc[nr, "Qualitative_Feedback"].isna().all()
    assert frame.loc[nr, "Trust_Score_Likert"].isna().all()
