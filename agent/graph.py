from datetime import datetime, timezone
import uuid
from typing import Any, Dict
from langgraph.graph import StateGraph, END

from agent.guardrails import default_guardrails
from agent.state import AgentState
from llm.ollama_client import generate
from llm.prompts import explanation_prompt
from models.explain import explain_prediction

REQUIRED_EVENT_FIELDS = [
    "customer_id",
    "subscription_id",
    "plan_amount",
    "payment_method",
    "failure_reason",
]


def detect(state: AgentState) -> Dict[str, Any]:
    for field in REQUIRED_EVENT_FIELDS:
        if field not in state or state[field] is None:
            raise ValueError(f"Missing required field in failed-payment event: '{field}'")

    event_id = state.get("event_id") or f"evt_{uuid.uuid4().hex[:10]}"
    customer_tenure_days = int(state.get("customer_tenure_days", 0))
    prior_failure_count = int(state.get("prior_failure_count", 0))
    prior_recovery_count = int(state.get("prior_recovery_count", 0))
    days_since_last_success = int(state.get("days_since_last_success", 0))

    return {
        "event_id": event_id,
        "customer_id": str(state["customer_id"]),
        "subscription_id": str(state["subscription_id"]),
        "plan_amount": float(state["plan_amount"]),
        "payment_method": str(state["payment_method"]),
        "failure_reason": str(state["failure_reason"]),
        "customer_tenure_days": customer_tenure_days,
        "prior_failure_count": prior_failure_count,
        "prior_recovery_count": prior_recovery_count,
        "days_since_last_success": days_since_last_success,
    }


def diagnose(state: AgentState) -> Dict[str, Any]:
    feature_dict = {
        "plan_amount": state["plan_amount"],
        "payment_method": state["payment_method"],
        "failure_reason": state["failure_reason"],
        "customer_tenure_days": state["customer_tenure_days"],
        "prior_failure_count": state["prior_failure_count"],
        "prior_recovery_count": state["prior_recovery_count"],
        "days_since_last_success": state["days_since_last_success"],
    }

    shap_output = explain_prediction(feature_dict, top_k=3)
    recovery_probability = shap_output["recovery_probability"]
    predicted_label = shap_output["predicted_label"]

    prompt = explanation_prompt(shap_output)
    explanation = generate(prompt)

    return {
        "recovery_probability": recovery_probability,
        "predicted_label": predicted_label,
        "shap_output": shap_output,
        "explanation": explanation,
    }


def decide(state: AgentState) -> Dict[str, Any]:
    guardrail_result = default_guardrails.evaluate(
        recovery_probability=state["recovery_probability"],
        prior_failure_count=state["prior_failure_count"],
        failure_reason=state["failure_reason"],
        plan_amount=state["plan_amount"],
    )

    return {
        "decision": guardrail_result["decision"],
        "delay_hours": guardrail_result["delay_hours"],
        "decision_reasoning": guardrail_result["reasoning"],
    }


def act(state: AgentState) -> Dict[str, Any]:
    action_result = {
        "status": "staged_action",
        "action": state["decision"],
        "delay_hours": state.get("delay_hours", 0),
        "target_subscription": state["subscription_id"],
        "plan_amount": state["plan_amount"],
        "reasoning": state.get("decision_reasoning", ""),
    }

    return {"action_result": action_result}


def log(state: AgentState) -> Dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()
    log_record = {
        "event_id": state["event_id"],
        "input": {
            "customer_id": state["customer_id"],
            "subscription_id": state["subscription_id"],
            "plan_amount": state["plan_amount"],
            "payment_method": state["payment_method"],
            "failure_reason": state["failure_reason"],
            "customer_tenure_days": state["customer_tenure_days"],
            "prior_failure_count": state["prior_failure_count"],
            "prior_recovery_count": state["prior_recovery_count"],
            "days_since_last_success": state["days_since_last_success"],
        },
        "model_score": state["recovery_probability"],
        "explanation": state["explanation"],
        "decision": state["decision"],
        "action": state["action_result"],
        "timestamp": now_iso,
    }

    return {
        "timestamp": now_iso,
        "log_record": log_record,
    }


def build_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    workflow.add_node("detect", detect)
    workflow.add_node("diagnose", diagnose)
    workflow.add_node("decide", decide)
    workflow.add_node("act", act)
    workflow.add_node("log", log)

    workflow.set_entry_point("detect")

    workflow.add_edge("detect", "diagnose")
    workflow.add_edge("diagnose", "decide")
    workflow.add_edge("decide", "act")
    workflow.add_edge("act", "log")
    workflow.add_edge("log", END)

    return workflow


app = build_graph().compile()


def run_agent(event: Dict[str, Any]) -> Dict[str, Any]:
    return app.invoke(event)
