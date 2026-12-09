import numpy as np

from app.data_generator import generate
from app.model import train
from app.simulation import simulate_policy_strategies


def test_policy_simulation_is_seeded_and_reports_action_specific_outcomes():
    frame = generate(400, seed=56).reset_index(drop=True)
    train_frame = generate(600, seed=57)
    probabilities = train(train_frame).predict_proba(frame)[:, 1]

    first = simulate_policy_strategies(frame, probabilities, seed=9001)
    second = simulate_policy_strategies(frame, probabilities, seed=9001)

    assert first == second
    for policy in ("no_action", "always_retry", "fixed_rule", "recoverai_policy"):
        result = first[policy]
        assert result["simulated_successful_recoveries"] <= len(frame)
        assert result["simulated_action_successes"] <= result["actions_performed"]
        assert result["failed_retry_attempts"] <= result["retry_actions"]
        assert result["estimated_operational_cost"] >= 0
    assert first["no_action"]["actions_performed"] == 0
    assert first["no_action"]["simulated_no_action_recoveries"] == (
        first["no_action"]["simulated_successful_recoveries"]
    )
    assert first["assumptions"]["retry_operational_cost"] == 20
    assert "not causal" in first["assumptions"]["interpretation"]


def test_policy_simulation_validates_probability_alignment():
    frame = generate(10, seed=9)

    try:
        simulate_policy_strategies(frame, np.zeros(9), seed=1)
    except ValueError as error:
        assert "exactly one" in str(error)
    else:
        raise AssertionError("Mismatched model scores must be rejected")
