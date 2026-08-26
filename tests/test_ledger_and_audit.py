import uuid
from ledger.database import init_db
from ledger.repository import (
    record_payment_failure,
    record_recovery_action,
    log_audit_event,
    get_all_recovery_records,
    get_audit_trail,
    get_revenue_metrics,
)


def test_ledger_records_and_audit_logging():
    init_db()

    failure_id = f"fail_{uuid.uuid4().hex[:10]}"
    customer_id = "fake_cust_test_01"
    subscription_id = "fake_sub_test_01"

    # 1. Record Failure
    recorded_fail_id = record_payment_failure({
        "id": failure_id,
        "customer_id": customer_id,
        "subscription_id": subscription_id,
        "plan_amount": 1999.0,
        "payment_method": "credit_card",
        "failure_reason": "card_expired",
        "customer_tenure_days": 200,
        "prior_failure_count": 1,
        "prior_recovery_count": 0,
        "days_since_last_success": 35,
    })
    assert recorded_fail_id == failure_id

    # 2. Record Recovery Action
    action_id = record_recovery_action({
        "payment_failure_id": failure_id,
        "model_score": 0.45,
        "shap_top_features": [{"feature": "card_expired", "shap_value": -0.8}],
        "decision": "PAYMENT_LINK_DRAFT",
        "retry_count": 1,
        "execution_status": "EXECUTED_PAYMENT_LINK",
        "is_recovered": True,
        "recovered_amount": 1999.0,
    })
    assert action_id.startswith("act_")

    # 3. Log Audit Step
    log_id = log_audit_event(
        payment_failure_id=failure_id,
        node_name="test_node",
        action_type="PAYMENT_LINK_DRAFT",
        input_payload={"test_in": 123},
        output_payload={"test_out": 456},
    )
    assert log_id.startswith("aud_")

    # 4. Verify retrieval
    all_records = get_all_recovery_records(limit=50)
    matching = [r for r in all_records if r["failure_id"] == failure_id]
    assert len(matching) >= 1
    assert matching[0]["customer_id"] == customer_id
    assert matching[0]["plan_amount"] == 1999.0

    # 5. Verify audit trail
    trail = get_audit_trail(failure_id)
    assert len(trail) >= 1
    assert trail[0]["node_name"] == "test_node"

    # 6. Verify revenue metrics
    metrics = get_revenue_metrics()
    assert metrics["total_failures_processed"] >= 1
    assert metrics["total_amount_at_risk"] >= 1999.0
