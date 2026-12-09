"""Reproducible, leakage-aware synthetic model and policy experiments."""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score

from .data_generator import generate
from .config import MIN_RECOVERY_CONFIDENCE
from .model import (
    FEATURES,
    bootstrap_metric_intervals,
    benchmark_models,
    calibration_summary,
    classification_metrics,
    logistic_coefficient_summary,
    permutation_feature_importance,
    precision_recall_summary,
    select_cost_sensitive_threshold,
    train,
)
from .simulation import simulate_policy_strategies


GENERATOR_SEEDS = (101, 102, 103, 104, 105)
SPLIT_SEED = 17


def _partition(df):
    train_validation, test_df = train_test_split(
        df, test_size=0.20, random_state=SPLIT_SEED, stratify=df.label_recovered
    )
    train_df, validation_df = train_test_split(
        train_validation, test_size=0.25, random_state=SPLIT_SEED, stratify=train_validation.label_recovered
    )
    return train_df, validation_df, test_df


def subgroup_performance(test_df, probabilities, threshold, minimum_group_size=20):
    summaries = {}
    for column in ("payment_method", "gateway", "merchant_category", "failure_code"):
        groups = {}
        for value, group in test_df.groupby(column, sort=True):
            if len(group) < minimum_group_size:
                continue
            labels = group["label_recovered"].to_numpy(dtype=int)
            indices = test_df.index.get_indexer(group.index)
            group_probabilities = probabilities[indices]
            predictions = (group_probabilities >= threshold).astype(int)
            groups[str(value)] = {
                "rows": int(len(group)),
                "positive_rate": round(float(labels.mean()), 4),
                "roc_auc": classification_metrics(
                    labels, group_probabilities, threshold
                )["roc_auc"] if len(np.unique(labels)) == 2 else None,
                "precision": round(float(precision_score(labels, predictions, zero_division=0)), 4),
                "recall": round(float(recall_score(labels, predictions, zero_division=0)), 4),
                "f1": round(float(f1_score(labels, predictions, zero_division=0)), 4),
                "brier_score": round(float(brier_score_loss(labels, group_probabilities)), 4),
            }
        summaries[column] = groups
    return summaries


def evaluate_seed(seed, n=10000):
    df = generate(n, seed=seed)
    train_df, validation_df, test_df = _partition(df)
    model = train(train_df)
    balanced_model = train(train_df, class_weight="balanced")
    probabilities = model.predict_proba(test_df[FEATURES])[:, 1]
    validation_probabilities = model.predict_proba(validation_df[FEATURES])[:, 1]
    balanced_probabilities = balanced_model.predict_proba(test_df[FEATURES])[:, 1]
    model_metrics = classification_metrics(test_df.label_recovered, probabilities)
    balanced_metrics = classification_metrics(test_df.label_recovered, balanced_probabilities)
    training_prevalence = float(train_df.label_recovered.mean())
    baseline_probabilities = np.full(len(test_df), training_prevalence)
    baseline_metrics = classification_metrics(test_df.label_recovered, baseline_probabilities)
    threshold_selection = select_cost_sensitive_threshold(
        validation_df.label_recovered, validation_probabilities
    )
    selected_threshold = threshold_selection["selected_threshold"]
    cost_sensitive_metrics = classification_metrics(
        test_df.label_recovered, probabilities, threshold=selected_threshold
    )
    confusion = cost_sensitive_metrics["confusion_matrix"]
    cost_sensitive_metrics["mean_cost_units"] = round(
        (threshold_selection["false_positive_cost_units"] * confusion["fp"]
         + threshold_selection["false_negative_cost_units"] * confusion["fn"])
        / len(test_df),
        4,
    )
    policy_benchmark = simulate_policy_strategies(
        test_df, probabilities, seed=seed + 9000
    )
    calibration = calibration_summary(test_df.label_recovered, probabilities)
    return {
        "model_metrics": model_metrics,
        "balanced_metrics": balanced_metrics,
        "baseline_metrics": baseline_metrics,
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(validation_df)),
        "test_rows": int(len(test_df)),
        "training_prevalence": round(training_prevalence, 4),
        "test_positive_rate": round(float(test_df.label_recovered.mean()), 4),
        "classification_threshold": 0.5,
        "policy_confidence_threshold": MIN_RECOVERY_CONFIDENCE,
        "validation_threshold_selection": threshold_selection,
        "cost_sensitive_test_metrics": cost_sensitive_metrics,
        "test_bootstrap_95_percent_intervals": bootstrap_metric_intervals(
            test_df.label_recovered, probabilities
        ),
        "test_subgroup_performance": subgroup_performance(
            test_df, probabilities, selected_threshold
        ),
        "calibration": calibration,
        "precision_recall_curve": precision_recall_summary(
            test_df.label_recovered, probabilities
        ),
        "policy_benchmark": policy_benchmark,
        "evaluation_rows": int(n),
    }


def _summarize_repeated(results):
    metrics = ("roc_auc", "pr_auc", "precision", "recall", "f1", "brier_score")
    repeated_summary = {}
    for model_name, metrics_key in (
        ("logistic_regression", "model_metrics"),
        ("class_weighted_logistic_regression", "balanced_metrics"),
        ("training_prevalence_baseline", "baseline_metrics"),
    ):
        repeated_summary[model_name] = {}
        for metric in metrics:
            values = np.array([result[metrics_key][metric] for result in results], dtype=float)
            repeated_summary[model_name][metric] = {
                "mean": round(float(values.mean()), 4),
                "std": round(float(values.std(ddof=1)), 4),
            }
    return repeated_summary


def _summarize_policy_simulation(results):
    summary = {}
    metrics = (
        "actions_performed",
        "simulated_successful_recoveries",
        "simulated_action_successes",
        "simulated_recovered_amount",
        "expected_recovered_amount",
        "estimated_operational_cost",
        "net_simulated_value",
        "expected_incremental_net_value_vs_no_action",
    )
    for policy in ("no_action", "always_retry", "fixed_rule", "recoverai_policy"):
        summary[policy] = {}
        for metric in metrics:
            values = np.asarray(
                [result["policy_benchmark"][policy][metric] for result in results],
                dtype=float,
            )
            summary[policy][metric] = {
                "mean": round(float(values.mean()), 2),
                "std": round(float(values.std(ddof=1)), 2),
            }
    return summary


def run(n=10000):
    if n < 100:
        raise ValueError("n must be at least 100 for stratified five-fold evaluation")
    results = [evaluate_seed(seed, n) for seed in GENERATOR_SEEDS]
    primary = results[0]

    split = int(n * 0.80)
    temporal_df = generate(n, seed=106).sort_values("created_at")
    temporal_train = temporal_df.iloc[:split]
    temporal_test = temporal_df.iloc[split:]
    temporal_model = train(temporal_train)
    temporal_probabilities = temporal_model.predict_proba(temporal_test[FEATURES])[:, 1]
    temporal_metrics = classification_metrics(
        temporal_test["label_recovered"], temporal_probabilities
    )

    benchmark_df = generate(n, seed=101)
    benchmark_train, _, benchmark_test = _partition(benchmark_df)
    benchmark_model = train(benchmark_train)
    model_benchmark = benchmark_models(benchmark_train, benchmark_test)
    feature_importance = permutation_feature_importance(benchmark_model, benchmark_test)
    coefficient_summary = logistic_coefficient_summary(benchmark_model)

    sensitivity = {}
    scenarios = {
        "higher_network_failure_frequency": {"network_failure_multiplier": 2.0},
        "noisier_synthetic_labels": {"label_noise": 1.2},
        "larger_transaction_amounts": {"amount_multiplier": 1.25},
        "lower_customer_success_history": {"customer_history_shift": -0.1},
        "less_effective_retry_signal": {"retry_effect": 1.75},
    }
    for offset, (name, parameters) in enumerate(scenarios.items(), start=201):
        scenario_df = generate(n, seed=offset, **parameters).sort_values("created_at")
        scenario_test = scenario_df.iloc[split:]
        scenario_probabilities = temporal_model.predict_proba(scenario_test[FEATURES])[:, 1]
        sensitivity[name] = classification_metrics(
            scenario_test["label_recovered"], scenario_probabilities
        )

    return {
        **primary["model_metrics"],
        **{key: value for key, value in primary.items() if key != "model_metrics"},
        "generator_seeds": list(GENERATOR_SEEDS),
        "split_seed": SPLIT_SEED,
        "repeated_run_summary": _summarize_repeated(results),
        "repeated_policy_simulation_summary": _summarize_policy_simulation(results),
        "temporal_split": temporal_metrics,
        "temporal_train_rows": int(len(temporal_train)),
        "temporal_test_rows": int(len(temporal_test)),
        "model_benchmark": model_benchmark,
        "permutation_feature_importance": feature_importance,
        "logistic_coefficient_summary": coefficient_summary,
        "sensitivity_analysis": sensitivity,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2))
