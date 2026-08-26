from datetime import datetime, timezone
import json
import uuid
from typing import Any, Dict, List, Optional
from sqlalchemy import func, desc
from sqlalchemy.orm import Session

from ledger.database import get_db_session
from ledger.models import PaymentFailureRecord, RecoveryActionRecord, AuditLogRecord


def record_payment_failure(failure_data: Dict[str, Any], session: Optional[Session] = None) -> str:
    def _execute(s: Session) -> str:
        record_id = failure_data.get("id") or f"fail_{uuid.uuid4().hex[:12]}"
        failure = PaymentFailureRecord(
            id=record_id,
            customer_id=failure_data["customer_id"],
            subscription_id=failure_data["subscription_id"],
            invoice_id=failure_data.get("invoice_id"),
            payment_id=failure_data.get("payment_id"),
            plan_amount=float(failure_data["plan_amount"]),
            payment_method=failure_data["payment_method"],
            failure_reason=failure_data["failure_reason"],
            customer_tenure_days=int(failure_data.get("customer_tenure_days", 0)),
            prior_failure_count=int(failure_data.get("prior_failure_count", 0)),
            prior_recovery_count=int(failure_data.get("prior_recovery_count", 0)),
            days_since_last_success=int(failure_data.get("days_since_last_success", 0)),
            failed_at=failure_data.get("failed_at") or datetime.now(timezone.utc),
        )
        s.merge(failure)
        return record_id

    if session is not None:
        return _execute(session)
    with get_db_session() as s:
        return _execute(s)


def record_recovery_action(action_data: Dict[str, Any], session: Optional[Session] = None) -> str:
    def _execute(s: Session) -> str:
        action_id = action_data.get("id") or f"act_{uuid.uuid4().hex[:12]}"
        shap_payload = action_data.get("shap_top_features")
        if isinstance(shap_payload, (list, dict)):
            shap_json = json.dumps(shap_payload)
        else:
            shap_json = shap_payload

        rzp_payload = action_data.get("razorpay_response")
        if isinstance(rzp_payload, (list, dict)):
            rzp_json = json.dumps(rzp_payload)
        else:
            rzp_json = rzp_payload

        action = RecoveryActionRecord(
            id=action_id,
            payment_failure_id=action_data["payment_failure_id"],
            model_score=float(action_data["model_score"]),
            shap_top_features=shap_json,
            decision=action_data["decision"],
            retry_count=int(action_data.get("retry_count", 0)),
            next_retry_at=action_data.get("next_retry_at"),
            llm_explanation=action_data.get("llm_explanation"),
            llm_message_draft=action_data.get("llm_message_draft"),
            execution_status=action_data.get("execution_status", "PENDING"),
            razorpay_response=rzp_json,
            is_recovered=bool(action_data.get("is_recovered", False)),
            recovered_amount=float(action_data.get("recovered_amount", 0.0)),
            recovered_at=action_data.get("recovered_at"),
        )
        s.merge(action)
        return action_id

    if session is not None:
        return _execute(session)
    with get_db_session() as s:
        return _execute(s)


def log_audit_event(
    payment_failure_id: str,
    node_name: str,
    action_type: str,
    input_payload: Optional[Dict[str, Any]] = None,
    output_payload: Optional[Dict[str, Any]] = None,
    session: Optional[Session] = None,
) -> str:
    def _execute(s: Session) -> str:
        log_id = f"aud_{uuid.uuid4().hex[:12]}"
        log = AuditLogRecord(
            id=log_id,
            payment_failure_id=payment_failure_id,
            node_name=node_name,
            action_type=action_type,
            input_payload=json.dumps(input_payload) if input_payload is not None else None,
            output_payload=json.dumps(output_payload) if output_payload is not None else None,
            timestamp=datetime.now(timezone.utc),
        )
        s.add(log)
        return log_id

    if session is not None:
        return _execute(session)
    with get_db_session() as s:
        return _execute(s)


def get_all_recovery_records(limit: int = 200) -> List[Dict[str, Any]]:
    with get_db_session() as session:
        results = (
            session.query(PaymentFailureRecord, RecoveryActionRecord)
            .join(RecoveryActionRecord, PaymentFailureRecord.id == RecoveryActionRecord.payment_failure_id)
            .order_by(desc(RecoveryActionRecord.created_at))
            .limit(limit)
            .all()
        )

        records = []
        for failure, action in results:
            records.append({
                "action_id": action.id,
                "failure_id": failure.id,
                "customer_id": failure.customer_id,
                "subscription_id": failure.subscription_id,
                "plan_amount": failure.plan_amount,
                "payment_method": failure.payment_method,
                "failure_reason": failure.failure_reason,
                "customer_tenure_days": failure.customer_tenure_days,
                "prior_failure_count": failure.prior_failure_count,
                "prior_recovery_count": failure.prior_recovery_count,
                "days_since_last_success": failure.days_since_last_success,
                "model_score": action.model_score,
                "decision": action.decision,
                "retry_count": action.retry_count,
                "llm_explanation": action.llm_explanation,
                "llm_message_draft": action.llm_message_draft,
                "execution_status": action.execution_status,
                "is_recovered": action.is_recovered,
                "recovered_amount": action.recovered_amount,
                "created_at": action.created_at.isoformat() if action.created_at else None,
            })
        return records


def get_audit_trail(payment_failure_id: str) -> List[Dict[str, Any]]:
    with get_db_session() as session:
        logs = (
            session.query(AuditLogRecord)
            .filter(AuditLogRecord.payment_failure_id == payment_failure_id)
            .order_by(AuditLogRecord.timestamp.asc())
            .all()
        )
        return [
            {
                "id": log.id,
                "node_name": log.node_name,
                "action_type": log.action_type,
                "input_payload": json.loads(log.input_payload) if log.input_payload else {},
                "output_payload": json.loads(log.output_payload) if log.output_payload else {},
                "timestamp": log.timestamp.isoformat() if log.timestamp else None,
            }
            for log in logs
        ]


def get_revenue_metrics() -> Dict[str, Any]:
    with get_db_session() as session:
        total_failures = session.query(func.count(PaymentFailureRecord.id)).scalar() or 0
        total_at_risk = session.query(func.sum(PaymentFailureRecord.plan_amount)).scalar() or 0.0

        recovered_records = (
            session.query(
                func.count(RecoveryActionRecord.id),
                func.sum(RecoveryActionRecord.recovered_amount),
            )
            .filter(RecoveryActionRecord.is_recovered.is_(True))
            .first()
        )

        recovered_count = recovered_records[0] if recovered_records else 0
        recovered_amount = recovered_records[1] if recovered_records and recovered_records[1] else 0.0

        actual_recovery_rate = (recovered_count / total_failures) if total_failures > 0 else 0.0

        # Naive baseline (historical blind retry heuristic: ~38% standard recovery rate)
        naive_baseline_rate = 0.38
        naive_amount = total_at_risk * naive_baseline_rate
        uplift_rate = (
            ((actual_recovery_rate - naive_baseline_rate) / naive_baseline_rate * 100.0)
            if actual_recovery_rate > 0
            else 0.0
        )
        uplift_amount = max(0.0, recovered_amount - naive_amount)

        # Decision breakdown
        decisions_query = (
            session.query(RecoveryActionRecord.decision, func.count(RecoveryActionRecord.id))
            .group_by(RecoveryActionRecord.decision)
            .all()
        )
        decisions_dict = {d: count for d, count in decisions_query}

        return {
            "total_failures_processed": total_failures,
            "total_amount_at_risk": float(total_at_risk),
            "total_amount_recovered": float(recovered_amount),
            "recovery_rate_pct": round(actual_recovery_rate * 100.0, 2),
            "naive_baseline_rate_pct": round(naive_baseline_rate * 100.0, 2),
            "uplift_pct": round(uplift_rate, 2),
            "uplift_amount": round(uplift_amount, 2),
            "decision_distribution": decisions_dict,
        }
