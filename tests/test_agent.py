from unittest.mock import patch
import pytest
import requests

from agent.graph import run_agent, detect
from agent.guardrails import DECISION_RETRY_NOW, DECISION_RETRY_SCHEDULED, DECISION_ESCALATE
from llm.ollama_client import generate, OllamaUnavailableError
from ledger.store import init_db, write_attempt, get_all_attempts


@pytest.fixture(autouse=True)
def mock_ollama_generate():
    with patch(
        "agent.graph.generate",
        return_value="Mocked plain-English SHAP explanation: Model predicts high recovery due to positive prior history.",
    ) as mock:
        yield mock


def test_agent_transient_error_retry_now():
    event = {
        "customer_id": "fake_cust_01",
        "subscription_id": "fake_sub_01",
        "plan_amount": 499.0,
        "payment_method": "upi",
        "failure_reason": "bank_timeout",
        "customer_tenure_days": 300,
        "prior_failure_count": 0,
        "prior_recovery_count": 0,
        "days_since_last_success": 10,
    }

    result = run_agent(event)

    assert result["decision"] == DECISION_RETRY_NOW
    assert result["delay_hours"] == 0
    assert result["recovery_probability"] > 0.50
    assert "Mocked plain-English" in result["explanation"]
    assert result["action_result"]["action"] == DECISION_RETRY_NOW
    assert result["log_record"]["input"]["customer_id"] == "fake_cust_01"


def test_agent_max_retries_exhausted_escalate():
    event = {
        "customer_id": "fake_cust_02",
        "subscription_id": "fake_sub_02",
        "plan_amount": 999.0,
        "payment_method": "card",
        "failure_reason": "bank_timeout",
        "customer_tenure_days": 180,
        "prior_failure_count": 3,  # Reached max_retries limit
        "prior_recovery_count": 1,
        "days_since_last_success": 45,
    }

    result = run_agent(event)

    assert result["decision"] == DECISION_ESCALATE
    assert result["action_result"]["action"] == DECISION_ESCALATE
    assert "maximum retry limit" in result["action_result"]["reasoning"]


def test_judge_demo_max_failure_fixture_end_to_end(tmp_path):
    db_file = tmp_path / "test_demo_case.db"
    db_url = f"sqlite:///{db_file}"
    init_db(db_url)

    # Demo case fixture: bank_timeout with prior_failure_count = 3 (at guardrail limit)
    event = {
        "customer_id": "fake_cust_max_fail_demo",
        "subscription_id": "fake_sub_max_fail_demo",
        "plan_amount": 1499.0,
        "payment_method": "card",
        "failure_reason": "bank_timeout",
        "customer_tenure_days": 365,
        "prior_failure_count": 3,
        "prior_recovery_count": 1,
        "days_since_last_success": 20,
    }

    result = run_agent(event)

    # 1. Decision must strictly be ESCALATE
    assert result["decision"] == DECISION_ESCALATE
    assert result["action_result"]["action"] == DECISION_ESCALATE

    # 2. Persist to ledger and verify
    record_id = write_attempt(
        {
            "customer_id": result["customer_id"],
            "subscription_id": result["subscription_id"],
            "plan_amount": result["plan_amount"],
            "payment_method": result["payment_method"],
            "failure_reason": result["failure_reason"],
            "customer_tenure_days": result["customer_tenure_days"],
            "prior_failure_count": result["prior_failure_count"],
            "prior_recovery_count": result["prior_recovery_count"],
            "days_since_last_success": result["days_since_last_success"],
            "recovery_probability": result["recovery_probability"],
            "shap_features": result.get("shap_output", {}),
            "decision": result["decision"],
            "action_taken": "razorpay_payment_link_escalation",
            "is_recovered": False,
            "recovered_amount": 0.0,
        },
        db_url=db_url,
    )

    records = get_all_attempts(db_url=db_url)
    assert len(records) == 1
    assert records[0]["customer_id"] == "fake_cust_max_fail_demo"
    assert records[0]["decision"] == "escalate"
    assert records[0]["prior_failure_count"] == 3


def test_ollama_down_raises_clean_unavailable_error():
    with patch("requests.post", side_effect=requests.exceptions.ConnectionError("Connection refused")):
        with pytest.raises(OllamaUnavailableError, match="Local Ollama model unavailable"):
            generate("Test prompt")


def test_agent_expired_card_escalate():
    event = {
        "customer_id": "fake_cust_03",
        "subscription_id": "fake_sub_03",
        "plan_amount": 1499.0,
        "payment_method": "card",
        "failure_reason": "expired_card",
        "customer_tenure_days": 400,
        "prior_failure_count": 0,
        "prior_recovery_count": 0,
        "days_since_last_success": 30,
    }

    result = run_agent(event)

    assert result["decision"] == DECISION_ESCALATE
    assert result["action_result"]["action"] == DECISION_ESCALATE


def test_agent_insufficient_funds_high_score_retry_scheduled():
    event = {
        "customer_id": "fake_cust_04",
        "subscription_id": "fake_sub_04",
        "plan_amount": 499.0,
        "payment_method": "upi",
        "failure_reason": "insufficient_funds",
        "customer_tenure_days": 600,
        "prior_failure_count": 1,
        "prior_recovery_count": 1,
        "days_since_last_success": 15,
    }

    result = run_agent(event)

    assert result["decision"] in (DECISION_RETRY_SCHEDULED, DECISION_ESCALATE)
    assert "log_record" in result
    assert "timestamp" in result["log_record"]


def test_detect_node_missing_required_fields():
    invalid_event = {
        "customer_id": "fake_cust_99",
    }

    with pytest.raises(ValueError, match="Missing required field"):
        detect(invalid_event)
