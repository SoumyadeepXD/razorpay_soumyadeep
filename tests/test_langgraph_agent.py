from unittest.mock import patch
from agent.graph import run_agent


def test_end_to_end_langgraph_recovery_workflow():
    event = {
        "customer_id": "fake_cust_test_graph",
        "subscription_id": "fake_sub_test_graph",
        "plan_amount": 999.0,
        "payment_method": "upi",
        "failure_reason": "bank_timeout",
        "customer_tenure_days": 350,
        "prior_failure_count": 0,
        "prior_recovery_count": 0,
        "days_since_last_success": 10,
    }

    with patch(
        "agent.graph.generate",
        return_value="Mock explanation: High recovery score driven by transient bank timeout.",
    ):
        result = run_agent(event)

    assert "event_id" in result
    assert "recovery_probability" in result
    assert 0.0 <= result["recovery_probability"] <= 1.0
    assert result["decision"] == "retry_now"
    assert result["delay_hours"] == 0
    assert "log_record" in result
    assert result["log_record"]["input"]["customer_id"] == "fake_cust_test_graph"
    assert result["log_record"]["decision"] == "retry_now"
