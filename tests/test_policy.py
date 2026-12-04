from app.policy import authorize

def test_retry_budget():
    assert not authorize({"amount": 1000, "retry_count": 2}, {"action": "retry", "confidence": 0.9}, 0.9)["allowed"]

def test_amount_limit():
    assert not authorize({"amount": 20000, "retry_count": 0}, {"action": "payment_link", "confidence": 0.9}, 0.9)["allowed"]

def test_confidence_uses_model_score_not_planner_claim():
    decision = authorize({"amount": 1000, "retry_count": 0}, {"action": "retry", "confidence": 0.99}, 0.4)
    assert not decision["allowed"]

def test_escalation_is_never_autonomously_authorized():
    decision = authorize({"amount": 1000, "retry_count": 0}, {"action": "escalate", "requires_approval": False}, 0.99)
    assert not decision["allowed"]

def test_invalid_model_probability_is_blocked():
    decision = authorize({"amount": 1000, "retry_count": 0}, {"action": "retry"}, float("nan"))
    assert not decision["allowed"]

def test_retry_for_nontransient_failure_is_blocked():
    transaction = {"amount": 1000, "retry_count": 0, "failure_code": "INSUFFICIENT_FUNDS"}
    decision = authorize(transaction, {"action": "retry", "requires_approval": False}, 0.95)
    assert not decision["allowed"]

def test_malformed_action_is_blocked_without_crashing():
    decision = authorize({"amount": 1000, "retry_count": 0}, ["retry"], 0.95)
    assert not decision["allowed"]
