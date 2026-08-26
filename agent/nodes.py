from datetime import datetime, timezone
import uuid
from typing import Any, Dict

from agent.guardrails import (
    evaluate_decision_guardrails,
    DECISION_PAYMENT_LINK_DRAFT,
    DECISION_AUTO_RETRY,
    DECISION_SMART_DUNNING,
    DECISION_CUSTOMER_ESCALATE,
    DECISION_HARD_ABANDON,
)
from agent.state import RecoveryAgentState
from integrations.razorpay_client import razorpay_client
from ledger.database import init_db
from ledger.repository import (
    record_payment_failure,
    record_recovery_action,
    log_audit_event,
)
from llm.client import ollama_client
from models.predictor import predict_recovery_probability, compute_shap_explanations


def detect_node(state: RecoveryAgentState) -> Dict[str, Any]:
    failure_id = state.get("failure_id") or f"fail_{uuid.uuid4().hex[:10]}"
    customer_id = state.get("customer_id") or "fake_cust_0001"
    subscription_id = state.get("subscription_id") or "fake_sub_0001"
    plan_amount = float(state.get("plan_amount", 999.0))
    payment_method = state.get("payment_method", "upi_autopay")
    failure_reason = state.get("failure_reason", "insufficient_funds")
    customer_tenure_days = int(state.get("customer_tenure_days", 180))
    prior_failure_count = int(state.get("prior_failure_count", 0))
    prior_recovery_count = int(state.get("prior_recovery_count", 0))
    days_since_last_success = int(state.get("days_since_last_success", 30))

    return {
        "failure_id": failure_id,
        "customer_id": customer_id,
        "subscription_id": subscription_id,
        "invoice_id": state.get("invoice_id"),
        "payment_id": state.get("payment_id"),
        "plan_amount": plan_amount,
        "payment_method": payment_method,
        "failure_reason": failure_reason,
        "customer_tenure_days": customer_tenure_days,
        "prior_failure_count": prior_failure_count,
        "prior_recovery_count": prior_recovery_count,
        "days_since_last_success": days_since_last_success,
    }


def diagnose_node(state: RecoveryAgentState) -> Dict[str, Any]:
    features = {
        "plan_amount": state["plan_amount"],
        "payment_method": state["payment_method"],
        "failure_reason": state["failure_reason"],
        "customer_tenure_days": state["customer_tenure_days"],
        "prior_failure_count": state["prior_failure_count"],
        "prior_recovery_count": state["prior_recovery_count"],
        "days_since_last_success": state["days_since_last_success"],
    }

    recovery_prob = predict_recovery_probability(features)
    shap_impacts = compute_shap_explanations(features, top_k=4)

    return {
        "model_score": recovery_prob,
        "shap_features": shap_impacts,
    }


def decide_node(state: RecoveryAgentState) -> Dict[str, Any]:
    decision_result = evaluate_decision_guardrails(
        failure_reason=state["failure_reason"],
        plan_amount=state["plan_amount"],
        recovery_probability=state["model_score"],
        prior_failure_count=state["prior_failure_count"],
        customer_tenure_days=state["customer_tenure_days"],
    )

    next_retry = decision_result.get("next_retry_at")
    next_retry_iso = next_retry.isoformat() if isinstance(next_retry, datetime) else None

    return {
        "decision": decision_result["decision"],
        "retry_count": decision_result["retry_count"],
        "next_retry_at": next_retry_iso,
        "decision_reasoning": decision_result["reasoning"],
    }


def explain_node(state: RecoveryAgentState) -> Dict[str, Any]:
    explanation = ollama_client.explain_recovery_likelihood(
        payment_context=state,
        shap_features=state.get("shap_features", []),
    )
    return {"llm_explanation": explanation}


def draft_message_node(state: RecoveryAgentState) -> Dict[str, Any]:
    draft = ollama_client.draft_customer_message(
        payment_context=state,
        decision=state["decision"],
    )
    return {"llm_message_draft": draft}


def act_node(state: RecoveryAgentState) -> Dict[str, Any]:
    decision = state["decision"]
    ref_id = state["failure_id"]

    if decision == DECISION_PAYMENT_LINK_DRAFT:
        response = razorpay_client.create_payment_link(
            customer_id=state["customer_id"],
            amount_inr=state["plan_amount"],
            description=f"Subscription Recovery - {state['subscription_id']}",
            reference_id=ref_id,
        )
        status = "EXECUTED_PAYMENT_LINK"

    elif decision in (DECISION_AUTO_RETRY, DECISION_SMART_DUNNING):
        response = razorpay_client.retry_subscription_charge(
            subscription_id=state["subscription_id"],
            invoice_id=state.get("invoice_id"),
        )
        status = "QUEUED_RETRY"

    elif decision == DECISION_CUSTOMER_ESCALATE:
        response = {
            "status": "escalated_to_account_team",
            "priority": "high_value_intervention",
            "customer_id": state["customer_id"],
            "plan_amount": state["plan_amount"],
        }
        status = "ESCALATED"

    else:  # HARD_ABANDON
        response = {
            "status": "abandoned_churn_prevention",
            "subscription_id": state["subscription_id"],
            "reason": state.get("decision_reasoning", "Exceeded failure budget"),
        }
        status = "ABANDONED"

    return {
        "execution_status": status,
        "razorpay_response": response,
    }


def audit_node(state: RecoveryAgentState) -> Dict[str, Any]:
    init_db()

    failure_data = {
        "id": state["failure_id"],
        "customer_id": state["customer_id"],
        "subscription_id": state["subscription_id"],
        "invoice_id": state.get("invoice_id"),
        "payment_id": state.get("payment_id"),
        "plan_amount": state["plan_amount"],
        "payment_method": state["payment_method"],
        "failure_reason": state["failure_reason"],
        "customer_tenure_days": state["customer_tenure_days"],
        "prior_failure_count": state["prior_failure_count"],
        "prior_recovery_count": state["prior_recovery_count"],
        "days_since_last_success": state["days_since_last_success"],
    }
    record_payment_failure(failure_data)

    # Recovery status estimation for simulated demo purposes
    is_recovered = state["model_score"] >= 0.50 and state["decision"] != DECISION_HARD_ABANDON
    recovered_amount = state["plan_amount"] if is_recovered else 0.0

    action_data = {
        "payment_failure_id": state["failure_id"],
        "model_score": state["model_score"],
        "shap_top_features": state.get("shap_features", []),
        "decision": state["decision"],
        "retry_count": state.get("retry_count", 0),
        "next_retry_at": datetime.fromisoformat(state["next_retry_at"]) if state.get("next_retry_at") else None,
        "llm_explanation": state.get("llm_explanation"),
        "llm_message_draft": state.get("llm_message_draft"),
        "execution_status": state.get("execution_status", "EXECUTED"),
        "razorpay_response": state.get("razorpay_response", {}),
        "is_recovered": is_recovered,
        "recovered_amount": recovered_amount,
        "recovered_at": datetime.now(timezone.utc) if is_recovered else None,
    }
    action_id = record_recovery_action(action_data)

    log_id = log_audit_event(
        payment_failure_id=state["failure_id"],
        node_name="agent_workflow_complete",
        action_type=state["decision"],
        input_payload={"model_score": state["model_score"], "reason": state["failure_reason"]},
        output_payload={"execution_status": state.get("execution_status"), "action_id": action_id},
    )

    return {
        "is_persisted": True,
        "audit_log_ids": [log_id],
    }
