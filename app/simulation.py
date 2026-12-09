"""Action-specific potential outcomes for controlled synthetic policy comparisons."""

import numpy as np
import pandas as pd

from .config import MAX_AUTONOMOUS_AMOUNT, MAX_RETRIES
from .planner import deterministic_plan
from .policy import authorize

ACTION_COSTS = {"retry": 20.0, "payment_link": 10.0}


def action_recovery_probabilities(transactions):
    transient = transactions["failure_code"].isin(("BANK_TIMEOUT", "NETWORK_ERROR")).to_numpy()
    link_suitable = transactions["failure_code"].isin(
        ("AUTHENTICATION_FAILURE", "INSUFFICIENT_FUNDS")
    ).to_numpy()
    prior_success = transactions["previous_success_rate"].to_numpy(dtype=float)
    historical_failure = transactions["customer_historical_failure_rate"].to_numpy(dtype=float)
    gateway_failure = transactions["gateway_failure_rate"].to_numpy(dtype=float)
    retries = transactions["retry_count"].to_numpy(dtype=float)
    tenure = np.minimum(transactions["customer_tenure_days"].to_numpy(dtype=float) / 1200, 1)
    no_action = np.clip(
        0.10 + 0.20 * prior_success + 0.08 * transient + 0.04 * tenure
        - 0.06 * historical_failure - 0.06 * gateway_failure - 0.025 * retries,
        0.01,
        0.40,
    )
    return {
        "no_action": no_action,
        "retry": np.clip(no_action + 0.48 * transient + 0.08 * prior_success - 0.08 * retries, 0.01, 0.95),
        "payment_link": np.clip(
            no_action + 0.28 * link_suitable + 0.05 * prior_success - 0.04 * retries,
            0.01,
            0.95,
        ),
    }


def _policy_action(row, action, probability):
    if action is None:
        return None, False
    plan = {
        "action": action,
        "confidence": float(probability),
        "requires_approval": action == "escalate" or float(row["amount"]) > MAX_AUTONOMOUS_AMOUNT,
    }
    return action, authorize(row, plan, probability)["allowed"]


def simulate_policy_strategies(transactions, probabilities, *, seed):
    """Compare policies using shared, action-specific synthetic outcomes.

    Probabilities and costs are explicit scenario assumptions, not estimated causal effects.
    """
    rows = transactions.reset_index(drop=True).to_dict(orient="records")
    probabilities = np.asarray(probabilities, dtype=float)
    if len(rows) != len(probabilities):
        raise ValueError("Each transaction must have exactly one model probability")
    rng = np.random.default_rng(seed)
    action_probabilities = action_recovery_probabilities(transactions.reset_index(drop=True))
    shared_draws = rng.random(len(rows))
    potential_outcomes = {
        action: shared_draws < action_probabilities[action]
        for action in action_probabilities
    }

    selections = {
        "no_action": {"actions": [None] * len(rows), "blocked": 0, "escalations": 0},
        "always_retry": {"actions": [], "blocked": 0, "escalations": 0},
        "fixed_rule": {"actions": [], "blocked": 0, "escalations": 0},
        "recoverai_policy": {"actions": [], "blocked": 0, "escalations": 0},
    }
    for row, probability in zip(rows, probabilities):
        transient = row["failure_code"] in ("BANK_TIMEOUT", "NETWORK_ERROR")
        within_limits = (
            int(row["retry_count"]) < MAX_RETRIES
            and float(row["amount"]) <= MAX_AUTONOMOUS_AMOUNT
        )
        always_action = "retry" if transient and within_limits else None
        action, allowed = _policy_action(row, always_action, probability)
        selections["always_retry"]["actions"].append(action if allowed else None)
        selections["always_retry"]["blocked"] += int(action is not None and not allowed)

        if within_limits and transient and float(row["previous_success_rate"]) >= 0.60:
            fixed_action = "retry"
        elif (
            within_limits
            and row["failure_code"] in ("AUTHENTICATION_FAILURE", "INSUFFICIENT_FUNDS")
            and float(row["previous_success_rate"]) >= 0.50
        ):
            fixed_action = "payment_link"
        else:
            fixed_action = None
        action, allowed = _policy_action(row, fixed_action, probability)
        selections["fixed_rule"]["actions"].append(action if allowed else None)
        selections["fixed_rule"]["blocked"] += int(action is not None and not allowed)

        proposal = deterministic_plan(row, float(probability))
        ai_action = proposal["action"]
        selections["recoverai_policy"]["escalations"] += int(ai_action == "escalate")
        action, allowed = _policy_action(row, ai_action, probability)
        selections["recoverai_policy"]["actions"].append(action if allowed else None)
        selections["recoverai_policy"]["blocked"] += int(action is not None and not allowed)

    results = {}
    for policy, selection in selections.items():
        actions = selection["actions"]
        successful = [
            bool(potential_outcomes[action or "no_action"][index])
            for index, action in enumerate(actions)
        ]
        amounts = transactions["amount"].to_numpy(dtype=float)
        expected_recovered = sum(
            amounts[index] * action_probabilities[action or "no_action"][index]
            for index, action in enumerate(actions)
        )
        expected_action_recovered = sum(
            amounts[index] * action_probabilities[action][index]
            for index, action in enumerate(actions) if action is not None
        )
        recovered = sum(amounts[index] for index, success in enumerate(successful) if success)
        counts = {action: actions.count(action) for action in ACTION_COSTS}
        action_count = sum(counts.values())
        cost = sum(ACTION_COSTS[action] * count for action, count in counts.items())
        net_value = float(recovered - cost)
        expected_net_value = float(expected_recovered - cost)
        results[policy] = {
            "actions_performed": int(action_count),
            "retry_actions": int(counts["retry"]),
            "payment_link_actions": int(counts["payment_link"]),
            "escalations_requested": int(selection["escalations"]),
            "policy_blocks": int(selection["blocked"]),
            "simulated_successful_recoveries": int(sum(successful)),
            "simulated_action_successes": int(sum(
                action is not None and successful[index] for index, action in enumerate(actions)
            )),
            "simulated_no_action_recoveries": int(sum(
                action is None and successful[index] for index, action in enumerate(actions)
            )),
            "failed_retry_attempts": int(counts["retry"] - sum(
                action == "retry" and successful[index] for index, action in enumerate(actions)
            )),
            "simulated_recovered_amount": round(float(recovered), 2),
            "expected_recovered_amount": round(float(expected_recovered), 2),
            "expected_incremental_recovered_amount_vs_no_action": 0.0,
            "estimated_operational_cost": round(float(cost), 2),
            "net_simulated_value": round(net_value, 2),
            "expected_net_simulated_value": round(expected_net_value, 2),
            "incremental_simulated_value_vs_no_action": 0.0,
            "expected_incremental_net_value_vs_no_action": 0.0,
            "expected_recovery_value_per_action": round(float(expected_action_recovered / action_count), 2)
            if action_count else 0.0,
        }

    no_action = results["no_action"]
    for policy, result in results.items():
        if policy == "assumptions":
            continue
        result["expected_incremental_recovered_amount_vs_no_action"] = round(
            result["expected_recovered_amount"] - no_action["expected_recovered_amount"], 2
        )
        result["incremental_simulated_value_vs_no_action"] = round(
            result["net_simulated_value"] - no_action["net_simulated_value"], 2
        )
        result["expected_incremental_net_value_vs_no_action"] = round(
            result["expected_net_simulated_value"] - no_action["expected_net_simulated_value"], 2
        )

    results["assumptions"] = {
        "retry_operational_cost": ACTION_COSTS["retry"],
        "payment_link_operational_cost": ACTION_COSTS["payment_link"],
        "successful_action_value": "transaction amount",
        "no_action": "A generated natural-recovery probability is allowed, but no intervention or action cost is applied.",
        "outcomes": "Shared seeded potential outcomes; no-action, retry, and payment-link probabilities are explicit feature-based scenario rules.",
        "mean_assumed_probability": {
            action: round(float(probability.mean()), 4)
            for action, probability in action_probabilities.items()
        },
        "interpretation": "Synthetic simulator comparison only; not causal uplift, real recoveries, or observed business costs.",
    }
    return results
