from datetime import datetime, timezone
import json
from typing import Any, Dict, Optional
from sqlalchemy import (
    Column,
    String,
    Float,
    Integer,
    Boolean,
    DateTime,
    Text,
    ForeignKey,
    Index,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class PaymentFailureRecord(Base):
    __tablename__ = "payment_failures"

    id = Column(String(64), primary_key=True)
    customer_id = Column(String(64), nullable=False, index=True)
    subscription_id = Column(String(64), nullable=False, index=True)
    invoice_id = Column(String(64), nullable=True)
    payment_id = Column(String(64), nullable=True)

    plan_amount = Column(Float, nullable=False)
    payment_method = Column(String(64), nullable=False)
    failure_reason = Column(String(64), nullable=False)

    customer_tenure_days = Column(Integer, nullable=False, default=0)
    prior_failure_count = Column(Integer, nullable=False, default=0)
    prior_recovery_count = Column(Integer, nullable=False, default=0)
    days_since_last_success = Column(Integer, nullable=False, default=0)

    failed_at = Column(DateTime, nullable=False, default=utcnow)
    created_at = Column(DateTime, nullable=False, default=utcnow)

    recovery_actions = relationship(
        "RecoveryActionRecord",
        back_populates="payment_failure",
        cascade="all, delete-orphan",
    )


class RecoveryActionRecord(Base):
    __tablename__ = "recovery_actions"

    id = Column(String(64), primary_key=True)
    payment_failure_id = Column(String(64), ForeignKey("payment_failures.id"), nullable=False, index=True)

    model_score = Column(Float, nullable=False)
    shap_top_features = Column(Text, nullable=True)  # JSON-encoded list of SHAP impacts
    decision = Column(String(32), nullable=False)  # AUTO_RETRY, PAYMENT_LINK_DRAFT, SMART_DUNNING, CUSTOMER_ESCALATE, HARD_ABANDON
    retry_count = Column(Integer, nullable=False, default=0)
    next_retry_at = Column(DateTime, nullable=True)

    llm_explanation = Column(Text, nullable=True)
    llm_message_draft = Column(Text, nullable=True)

    execution_status = Column(String(32), nullable=False, default="PENDING")  # EXECUTED, FAILED, SIMULATED, SKIPPED
    razorpay_response = Column(Text, nullable=True)  # JSON-encoded API response

    is_recovered = Column(Boolean, nullable=False, default=False)
    recovered_amount = Column(Float, nullable=False, default=0.0)
    recovered_at = Column(DateTime, nullable=True)

    created_at = Column(DateTime, nullable=False, default=utcnow)

    payment_failure = relationship("PaymentFailureRecord", back_populates="recovery_actions")

    def get_shap_features(self) -> list:
        if not self.shap_top_features:
            return []
        try:
            return json.loads(self.shap_top_features)
        except (ValueError, TypeError):
            return []

    def set_shap_features(self, features: list) -> None:
        self.shap_top_features = json.dumps(features)


class AuditLogRecord(Base):
    __tablename__ = "audit_ledger_logs"

    id = Column(String(64), primary_key=True)
    payment_failure_id = Column(String(64), nullable=False, index=True)
    node_name = Column(String(64), nullable=False)
    action_type = Column(String(64), nullable=False)
    input_payload = Column(Text, nullable=True)  # JSON-encoded input
    output_payload = Column(Text, nullable=True)  # JSON-encoded output
    timestamp = Column(DateTime, nullable=False, default=utcnow)


Index("idx_audit_failure_node", AuditLogRecord.payment_failure_id, AuditLogRecord.node_name)
Index("idx_action_decision_recovered", RecoveryActionRecord.decision, RecoveryActionRecord.is_recovered)
