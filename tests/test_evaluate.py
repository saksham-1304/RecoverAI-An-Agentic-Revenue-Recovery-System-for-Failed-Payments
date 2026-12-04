from app.evaluate import run


def test_evaluation_reports_baseline_and_actual_policy_counts():
    result = run()

    assert result["train_rows"] == 750
    assert result["test_rows"] == 250
    assert result["confusion_matrix"] == {"tn": 16, "fp": 46, "fn": 11, "tp": 177}
    assert result["balanced_metrics"]["f1"] == 0.722
    assert result["balanced_metrics"]["brier_score"] == 0.2053
    assert result["baseline_metrics"]["roc_auc"] == 0.5
    assert result["baseline_metrics"]["f1"] == 0.8584
    assert result["eligible_cases"] == 36
    assert result["policy_blocks"] == 214
    assert result["eligible_cases"] + result["policy_blocks"] == result["test_rows"]
    assert sum(result["policy_allowed_actions"].values()) == result["eligible_cases"]
    assert result["eligible_positive_label_amount"] <= result["eligible_amount"]
    assert "simulated_recovered_revenue" not in result
    assert "revenue_at_risk" not in result
    assert result["generator_seeds"] == [101, 102, 103, 104, 105]
    assert result["repeated_run_summary"]["logistic_regression"]["roc_auc"] == {
        "mean": 0.7739,
        "std": 0.018,
    }
    assert result["repeated_run_summary"]["training_prevalence_baseline"]["f1"] == {
        "mean": 0.8547,
        "std": 0.0069,
    }
    assert result["repeated_run_summary"]["class_weighted_logistic_regression"]["f1"] == {
        "mean": 0.7648,
        "std": 0.0301,
    }
