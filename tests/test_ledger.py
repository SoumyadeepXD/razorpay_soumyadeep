from pathlib import Path
from ledger.store import (
    init_db,
    write_attempt,
    get_total_at_risk,
    get_total_recovered,
    get_by_decision_type,
    get_summary_metrics,
    get_all_attempts,
    update_explanation,
)


def test_write_and_read_attempt(tmp_path: Path):
    db_file = tmp_path / "test_ledger.db"
    db_url = f"sqlite:///{db_file}"
    init_db(db_url)

    attempt_data = {
        "customer_id": "fake_cust_test_01",
        "subscription_id": "fake_sub_test_01",
        "plan_amount": 1499.0,
        "payment_method": "upi",
        "failure_reason": "bank_timeout",
        "customer_tenure_days": 180,
        "prior_failure_count": 0,
        "prior_recovery_count": 0,
        "days_since_last_success": 10,
        "recovery_probability": 0.82,
        "shap_features": {"top_features": [{"feature": "bank_timeout", "shap_value": 0.4}]},
        "decision": "retry_now",
        "action_taken": "razorpay_immediate_retry",
        "razorpay_order_id": "order_test_12345",
        "outcome": "recovered",
        "is_recovered": True,
        "recovered_amount": 1499.0,
        "explanation": None,
    }

    record_id = write_attempt(attempt_data, db_url=db_url)
    assert record_id.startswith("att_")

    records = get_all_attempts(limit=10, db_url=db_url)
    assert len(records) == 1
    rec = records[0]
    assert rec["id"] == record_id
    assert rec["customer_id"] == "fake_cust_test_01"
    assert rec["plan_amount"] == 1499.0
    assert rec["decision"] == "retry_now"
    assert rec["razorpay_order_id"] == "order_test_12345"
    assert rec["is_recovered"] is True
    assert rec["recovered_amount"] == 1499.0


def test_summary_helpers_on_fixture(tmp_path: Path):
    db_file = tmp_path / "test_summary.db"
    db_url = f"sqlite:///{db_file}"
    init_db(db_url)

    attempts = [
        {
            "customer_id": "fake_cust_01",
            "subscription_id": "fake_sub_01",
            "plan_amount": 1000.0,
            "payment_method": "upi",
            "failure_reason": "bank_timeout",
            "recovery_probability": 0.85,
            "decision": "retry_now",
            "action_taken": "retry",
            "is_recovered": True,
            "recovered_amount": 1000.0,
        },
        {
            "customer_id": "fake_cust_02",
            "subscription_id": "fake_sub_02",
            "plan_amount": 500.0,
            "payment_method": "card",
            "failure_reason": "insufficient_funds",
            "recovery_probability": 0.70,
            "decision": "retry_scheduled",
            "action_taken": "schedule_retry",
            "is_recovered": True,
            "recovered_amount": 500.0,
        },
        {
            "customer_id": "fake_cust_03",
            "subscription_id": "fake_sub_03",
            "plan_amount": 2000.0,
            "payment_method": "card",
            "failure_reason": "expired_card",
            "recovery_probability": 0.20,
            "decision": "escalate",
            "action_taken": "payment_link",
            "is_recovered": False,
            "recovered_amount": 0.0,
        },
    ]

    for a in attempts:
        write_attempt(a, db_url=db_url)

    total_at_risk = get_total_at_risk(db_url=db_url)
    total_recovered = get_total_recovered(db_url=db_url)
    decisions = get_by_decision_type(db_url=db_url)
    summary = get_summary_metrics(db_url=db_url)

    assert total_at_risk == 3500.0
    assert total_recovered == 1500.0
    assert decisions["retry_now"] == 1
    assert decisions["retry_scheduled"] == 1
    assert decisions["escalate"] == 1

    assert summary["total_attempts"] == 3
    assert summary["total_at_risk"] == 3500.0
    assert summary["total_recovered"] == 1500.0
    assert summary["recovered_count"] == 2
    assert summary["recovery_rate_pct"] == round(2 / 3 * 100, 2)


def test_lazy_explanation_update(tmp_path: Path):
    db_file = tmp_path / "test_lazy.db"
    db_url = f"sqlite:///{db_file}"
    init_db(db_url)

    attempt_data = {
        "customer_id": "fake_cust_lazy",
        "subscription_id": "fake_sub_lazy",
        "plan_amount": 999.0,
        "payment_method": "upi",
        "failure_reason": "bank_timeout",
        "recovery_probability": 0.75,
        "decision": "retry_now",
        "action_taken": "retry",
        "explanation": None,
    }
    rec_id = write_attempt(attempt_data, db_url=db_url)

    records = get_all_attempts(db_url=db_url)
    assert records[0]["explanation"] is None

    update_explanation(rec_id, "Generated explanation on dashboard inspection.", db_url=db_url)

    updated_records = get_all_attempts(db_url=db_url)
    assert updated_records[0]["explanation"] == "Generated explanation on dashboard inspection."
