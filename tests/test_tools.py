from app.tools import execute


def test_demo_execution_uses_simulator():
    result = execute({"id": "txn_test", "amount": 1250}, "retry")

    assert result.ok
    assert result.action == "retry"
    assert result.amount == 1250
    assert result.reference.startswith("sim_")
    assert "no external payment was attempted" in result.message


def test_simulated_timeout_is_not_marked_successful():
    result = execute({"id": "txn_test", "amount": 1250}, "retry", simulate_failure=True)

    assert not result.ok
    assert result.amount == 0
    assert result.reference is None
    assert "Simulated tool timeout" in result.message
