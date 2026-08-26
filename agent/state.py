from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    # Detect Node
    event_id: str
    customer_id: str
    subscription_id: str
    plan_amount: float
    payment_method: str
    failure_reason: str
    customer_tenure_days: int
    prior_failure_count: int
    prior_recovery_count: int
    days_since_last_success: int

    # Diagnose Node
    recovery_probability: float
    predicted_label: int
    shap_output: Dict[str, Any]
    explanation: str

    # Decide Node
    decision: str
    delay_hours: int
    decision_reasoning: str

    # Act Node
    action_result: Dict[str, Any]

    # Log Node
    timestamp: str
    log_record: Dict[str, Any]
    error: Optional[str]
