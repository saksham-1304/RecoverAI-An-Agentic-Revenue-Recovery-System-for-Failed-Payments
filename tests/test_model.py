from sklearn.model_selection import train_test_split

from app.data_generator import generate
from app.model import (
    FEATURES,
    bootstrap_metric_intervals,
    explain_prediction,
    logistic_coefficient_summary,
    select_cost_sensitive_threshold,
    train,
)


def test_logistic_explanation_returns_signed_local_contributions():
    frame = generate(400, seed=19)
    train_rows, test_rows = train_test_split(
        frame, test_size=0.25, random_state=17, stratify=frame["label_recovered"]
    )
    model = train(train_rows)

    explanation = explain_prediction(model, test_rows.iloc[0].to_dict())

    assert explanation["method"] == "logistic_regression_log_odds_contributions"
    assert explanation["contributions"]
    assert all(item["direction"] in {"increases", "decreases"} for item in explanation["contributions"])
    assert logistic_coefficient_summary(model)
    assert len(FEATURES) == 14


def test_cost_sensitive_threshold_is_selected_from_supplied_validation_data():
    selection = select_cost_sensitive_threshold(
        [0, 0, 1, 1], [.1, .4, .6, .9], thresholds=[.4, .6]
    )

    assert selection["selected_threshold"] == .6
    assert selection["selected_validation_cost_units"] == 0
    assert selection["false_negative_cost_units"] == 2


def test_bootstrap_intervals_are_reproducible_and_ordered():
    labels = [0, 0, 0, 1, 1, 1]
    probabilities = [.1, .2, .4, .6, .8, .9]

    first = bootstrap_metric_intervals(labels, probabilities, n_bootstrap=30, seed=7)
    second = bootstrap_metric_intervals(labels, probabilities, n_bootstrap=30, seed=7)

    assert first == second
    for interval in first.values():
        assert interval["lower_95"] <= interval["upper_95"]
