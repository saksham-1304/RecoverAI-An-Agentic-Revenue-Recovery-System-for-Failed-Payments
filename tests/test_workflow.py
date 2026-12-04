from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi import HTTPException

from app import db, main
from app.tools import ToolResult


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()


def insert_transaction(txid, *, retry_count=0, amount=1500):
    connection = db.connect()
    connection.execute(
        """INSERT INTO transactions
        (id, customer_id, amount, payment_method, failure_code, failure_reason,
         previous_attempts, previous_success_rate, customer_tenure_days,
         retry_count, status, recovered_amount, created_at, metadata_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (txid, "cust_test", amount, "upi", "NETWORK_ERROR", "Network error",
         0, 0.9, 365, retry_count, "failed", 0, "2026-01-01T00:00:00+00:00", "{}"),
    )
    connection.commit()
    connection.close()


def configure_approved_retry(monkeypatch, *, execution_ok=True):
    monkeypatch.setattr(main, "load", lambda: object())
    monkeypatch.setattr(main, "predict", lambda model, tx: 0.91)
    monkeypatch.setattr(
        main,
        "plan",
        lambda tx, probability: {
            "action": "retry",
            "confidence": 0.01,
            "requires_approval": False,
            "planner": "test_planner",
        },
    )
    executions = []

    def execute(tx, action, simulate_failure=False):
        executions.append((tx["id"], action, simulate_failure))
        return ToolResult(execution_ok, action, "test result", "sim_test" if execution_ok else None,
                          float(tx["amount"]) if execution_ok else 0)

    monkeypatch.setattr(main, "execute", execute)
    return executions


def test_recovery_uses_model_score_and_rejects_repeat_action(database, monkeypatch):
    insert_transaction("txn_once")
    executions = configure_approved_retry(monkeypatch)

    first = main.recover("txn_once")
    with pytest.raises(HTTPException) as error:
        main.recover("txn_once")

    assert first["probability"] == 0.91
    assert first["policy"]["allowed"]
    assert error.value.status_code == 409
    assert len(executions) == 1
    connection = db.connect()
    row = connection.execute(
        "SELECT retry_count, status, recovered_amount FROM transactions WHERE id='txn_once'"
    ).fetchone()
    events = [row["event_type"] for row in connection.execute(
        "SELECT event_type FROM audit WHERE transaction_id='txn_once' ORDER BY id"
    )]
    connection.close()
    assert tuple(row) == (1, "recovery_actioned", 1500)
    assert events == ["diagnosis", "plan", "policy", "action_claimed", "execution", "action_blocked"]


def test_concurrent_recovery_requests_only_claim_once(database, monkeypatch):
    insert_transaction("txn_race")
    executions = configure_approved_retry(monkeypatch)
    predictions_ready = Barrier(2)

    def synchronized_prediction(model, transaction):
        predictions_ready.wait(timeout=5)
        return 0.91

    monkeypatch.setattr(main, "predict", synchronized_prediction)

    def invoke_recovery():
        try:
            return main.recover("txn_race"), None
        except HTTPException as error:
            return None, error.status_code

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: invoke_recovery(), range(2)))

    assert sum(response is not None for response, _ in results) == 1
    assert [status for _, status in results if status is not None] == [409]
    assert len(executions) == 1
    connection = db.connect()
    row = connection.execute(
        "SELECT retry_count, status FROM transactions WHERE id='txn_race'"
    ).fetchone()
    claimed_events = connection.execute(
        "SELECT COUNT(*) c FROM audit WHERE transaction_id='txn_race' AND event_type='action_claimed'"
    ).fetchone()["c"]
    connection.close()
    assert tuple(row) == (1, "recovery_actioned")
    assert claimed_events == 1


def test_simulated_tool_failure_records_full_audit_chain(database, monkeypatch):
    insert_transaction("txn_failure")
    executions = configure_approved_retry(monkeypatch, execution_ok=False)

    response = main.simulate_failure("txn_failure")

    assert response["probability"] == 0.91
    assert response["execution"]["ok"] is False
    assert executions == [("txn_failure", "retry", True)]
    connection = db.connect()
    row = connection.execute(
        "SELECT retry_count, status, recovered_amount FROM transactions WHERE id='txn_failure'"
    ).fetchone()
    events = [row["event_type"] for row in connection.execute(
        "SELECT event_type FROM audit WHERE transaction_id='txn_failure' ORDER BY id"
    )]
    connection.close()
    assert tuple(row) == (0, "failed", 0)
    assert events == ["diagnosis", "plan", "policy", "tool_failure"]


def test_metrics_name_simulator_value_explicitly(database, monkeypatch):
    insert_transaction("txn_metrics")
    configure_approved_retry(monkeypatch)
    main.recover("txn_metrics")

    response = main.metrics()

    assert response["simulated_actions"] == 1
    assert response["simulated_action_value"] == 1500
    assert "recovered" not in response
