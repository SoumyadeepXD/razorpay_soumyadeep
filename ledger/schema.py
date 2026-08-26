from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional
from sqlalchemy import (
    Column,
    String,
    Float,
    Integer,
    Boolean,
    DateTime,
    Text,
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class RecoveryAttempt(Base):
    __tablename__ = "recovery_attempts"

    id = Column(String(64), primary_key=True)
    customer_id = Column(String(64), nullable=False, index=True)
    subscription_id = Column(String(64), nullable=False, index=True)

    plan_amount = Column(Float, nullable=False)
    payment_method = Column(String(64), nullable=False)
    failure_reason = Column(String(64), nullable=False)

    customer_tenure_days = Column(Integer, nullable=False, default=0)
    prior_failure_count = Column(Integer, nullable=False, default=0)
    prior_recovery_count = Column(Integer, nullable=False, default=0)
    days_since_last_success = Column(Integer, nullable=False, default=0)

    recovery_probability = Column(Float, nullable=False)
    shap_features = Column(Text, nullable=True)  # JSON-encoded raw SHAP dict/list

    decision = Column(String(32), nullable=False)  # retry_now, retry_scheduled, escalate
    action_taken = Column(String(64), nullable=False)
    razorpay_order_id = Column(String(64), nullable=True)
    razorpay_payment_link = Column(String(255), nullable=True)

    outcome = Column(String(32), nullable=True)  # recovered, failed, escalated
    is_recovered = Column(Boolean, nullable=False, default=False)
    recovered_amount = Column(Float, nullable=False, default=0.0)

    explanation = Column(Text, nullable=True)  # Lazy-loaded on read/dashboard inspection
    created_at = Column(DateTime, nullable=False, default=utcnow)

    def get_shap_dict(self) -> Dict[str, Any]:
        if not self.shap_features:
            return {}
        try:
            return json.loads(self.shap_features)
        except (ValueError, TypeError):
            return {}

    def set_shap_dict(self, data: Dict[str, Any] | List[Any]) -> None:
        self.shap_features = json.dumps(data)
