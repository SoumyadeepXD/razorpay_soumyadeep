from agent.guardrails import (
    RecoveryGuardrails,
    default_guardrails,
    DECISION_RETRY_NOW,
    DECISION_RETRY_SCHEDULED,
    DECISION_ESCALATE,
)


def test_guardrail_retry_now_on_first_bank_timeout():
    result = default_guardrails.evaluate(
        recovery_probability=0.85,
        prior_failure_count=0,
        failure_reason="bank_timeout",
    )
    assert result["decision"] == DECISION_RETRY_NOW
    assert result["delay_hours"] == 0


def test_guardrail_retry_scheduled_on_second_bank_timeout():
    result = default_guardrails.evaluate(
        recovery_probability=0.80,
        prior_failure_count=1,
        failure_reason="bank_timeout",
    )
    assert result["decision"] == DECISION_RETRY_SCHEDULED
    assert result["delay_hours"] == 24


def test_guardrail_escalate_on_max_retries():
    custom_guardrails = RecoveryGuardrails(max_retries=3)
    result = custom_guardrails.evaluate(
        recovery_probability=0.90,
        prior_failure_count=3,
        failure_reason="bank_timeout",
    )
    assert result["decision"] == DECISION_ESCALATE
    assert "maximum retry limit" in result["reasoning"]


def test_guardrail_escalate_on_low_recovery_probability():
    custom_guardrails = RecoveryGuardrails(escalate_below_probability=0.30)
    result = custom_guardrails.evaluate(
        recovery_probability=0.20,
        prior_failure_count=0,
        failure_reason="insufficient_funds",
    )
    assert result["decision"] == DECISION_ESCALATE


def test_guardrail_escalate_on_expired_card():
    result = default_guardrails.evaluate(
        recovery_probability=0.60,
        prior_failure_count=0,
        failure_reason="expired_card",
    )
    assert result["decision"] == DECISION_ESCALATE


def test_guardrails_pure_determinism():
    args = {
        "recovery_probability": 0.75,
        "prior_failure_count": 1,
        "failure_reason": "insufficient_funds",
    }
    first_run = default_guardrails.evaluate(**args)
    second_run = default_guardrails.evaluate(**args)

    assert first_run == second_run
