from app.evaluate import run


def test_evaluation_reports_baseline_and_actual_policy_counts():
    result = run(n=1000)

    assert result["train_rows"] == 600
    assert result["validation_rows"] == 200
    assert result["test_rows"] == 200
    assert sum(result["confusion_matrix"].values()) == 200
    assert result["balanced_metrics"]["f1"] > 0
    assert result["balanced_metrics"]["brier_score"] > 0
    assert result["baseline_metrics"]["roc_auc"] == 0.5
    assert result["generator_seeds"] == [101, 102, 103, 104, 105]
    assert set(result["model_benchmark"]) == {
        "logistic_regression", "decision_tree", "random_forest",
        "gradient_boosting", "xgboost", "dummy"
    }
    assert set(result["policy_benchmark"]) == {
        "no_action", "recoverai_policy", "always_retry", "fixed_rule", "assumptions"
    }
    policies = [result["policy_benchmark"][name] for name in (
        "no_action", "recoverai_policy", "always_retry", "fixed_rule"
    )]
    assert all(item["actions_performed"] <= result["test_rows"] for item in policies)
    assert result["policy_benchmark"]["no_action"]["actions_performed"] == 0
    assert result["policy_benchmark"]["no_action"]["simulated_action_successes"] == 0
    assert all(item["simulated_successful_recoveries"] <= result["test_rows"] for item in policies)
    assert all(
        item["simulated_action_successes"] <= item["actions_performed"]
        for item in policies
    )
    assert "causal" in result["policy_benchmark"]["assumptions"]["interpretation"]
    assert len(result["calibration"]["bins"]) > 0
    assert 0 <= result["calibration"]["expected_calibration_error"] <= 1
    assert len(result["precision_recall_curve"]["points"]) <= 101
    assert result["validation_threshold_selection"]["selected_threshold"] in {
        item["threshold"] for item in result["validation_threshold_selection"]["validation_curve"]
    }
    assert result["cost_sensitive_test_metrics"]["f1"] > 0
    assert result["test_bootstrap_95_percent_intervals"]["roc_auc"]["lower_95"] <= (
        result["test_bootstrap_95_percent_intervals"]["roc_auc"]["upper_95"]
    )
    assert result["test_subgroup_performance"]["payment_method"]
    assert len(result["permutation_feature_importance"]) == 14
    assert "temporal_split" in result
    assert len(result["sensitivity_analysis"]) == 5
    assert "precision" in result["model_benchmark"]["logistic_regression"]["cv"]
    assert "recall" in result["model_benchmark"]["logistic_regression"]["cv"]
    assert result["model_benchmark"]["logistic_regression"]["training_time_seconds"] >= 0
    assert result["model_benchmark"]["logistic_regression"]["inference_time_ms_per_row"] >= 0
    assert result["evaluation_rows"] == 1000
