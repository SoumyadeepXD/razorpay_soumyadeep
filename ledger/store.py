from contextlib import contextmanager
from datetime import datetime, timezone
import json
import uuid
from typing import Any, Dict, Generator, List, Optional
from sqlalchemy import create_engine, func, desc
from sqlalchemy.orm import sessionmaker, Session

from config import config
from ledger.schema import Base, RecoveryAttempt

_ENGINES: Dict[str, Any] = {}
_SESSION_FACTORIES: Dict[str, Any] = {}


def get_engine(db_url: Optional[str] = None):
    target_url = db_url or config.DATABASE_URL
    if target_url not in _ENGINES:
        is_sqlite = target_url.startswith("sqlite")
        connect_args = {"check_same_thread": False} if is_sqlite else {}
        engine = create_engine(target_url, connect_args=connect_args, pool_pre_ping=True)
        _ENGINES[target_url] = engine
        _SESSION_FACTORIES[target_url] = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return _ENGINES[target_url]


def get_session_factory(db_url: Optional[str] = None):
    target_url = db_url or config.DATABASE_URL
    get_engine(target_url)
    return _SESSION_FACTORIES[target_url]


def init_db(db_url: Optional[str] = None) -> None:
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)


@contextmanager
def get_session(db_url: Optional[str] = None) -> Generator[Session, None, None]:
    factory = get_session_factory(db_url)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def write_attempt(attempt_data: Dict[str, Any], db_url: Optional[str] = None) -> str:
    init_db(db_url)
    record_id = attempt_data.get("id") or f"att_{uuid.uuid4().hex[:12]}"

    shap_data = attempt_data.get("shap_features")
    if isinstance(shap_data, (dict, list)):
        shap_json = json.dumps(shap_data)
    else:
        shap_json = shap_data

    attempt = RecoveryAttempt(
        id=record_id,
        customer_id=str(attempt_data["customer_id"]),
        subscription_id=str(attempt_data["subscription_id"]),
        plan_amount=float(attempt_data["plan_amount"]),
        payment_method=str(attempt_data["payment_method"]),
        failure_reason=str(attempt_data["failure_reason"]),
        customer_tenure_days=int(attempt_data.get("customer_tenure_days", 0)),
        prior_failure_count=int(attempt_data.get("prior_failure_count", 0)),
        prior_recovery_count=int(attempt_data.get("prior_recovery_count", 0)),
        days_since_last_success=int(attempt_data.get("days_since_last_success", 0)),
        recovery_probability=float(attempt_data["recovery_probability"]),
        shap_features=shap_json,
        decision=str(attempt_data["decision"]),
        action_taken=str(attempt_data["action_taken"]),
        razorpay_order_id=attempt_data.get("razorpay_order_id"),
        razorpay_payment_link=attempt_data.get("razorpay_payment_link"),
        outcome=attempt_data.get("outcome"),
        is_recovered=bool(attempt_data.get("is_recovered", False)),
        recovered_amount=float(attempt_data.get("recovered_amount", 0.0)),
        explanation=attempt_data.get("explanation"),
        created_at=attempt_data.get("created_at") or datetime.now(timezone.utc),
    )

    with get_session(db_url) as session:
        session.merge(attempt)

    return record_id


def get_total_at_risk(db_url: Optional[str] = None) -> float:
    init_db(db_url)
    with get_session(db_url) as session:
        total = session.query(func.sum(RecoveryAttempt.plan_amount)).scalar()
        return float(total or 0.0)


def get_total_recovered(db_url: Optional[str] = None) -> float:
    init_db(db_url)
    with get_session(db_url) as session:
        total = session.query(func.sum(RecoveryAttempt.recovered_amount)).filter(RecoveryAttempt.is_recovered.is_(True)).scalar()
        return float(total or 0.0)


def get_by_decision_type(db_url: Optional[str] = None) -> Dict[str, int]:
    init_db(db_url)
    with get_session(db_url) as session:
        rows = (
            session.query(RecoveryAttempt.decision, func.count(RecoveryAttempt.id))
            .group_by(RecoveryAttempt.decision)
            .all()
        )
        return {str(decision): int(count) for decision, count in rows}


def get_summary_metrics(db_url: Optional[str] = None) -> Dict[str, Any]:
    init_db(db_url)
    with get_session(db_url) as session:
        total_count = session.query(func.count(RecoveryAttempt.id)).scalar() or 0
        total_at_risk = session.query(func.sum(RecoveryAttempt.plan_amount)).scalar() or 0.0

        recovered_row = (
            session.query(
                func.count(RecoveryAttempt.id),
                func.sum(RecoveryAttempt.recovered_amount),
            )
            .filter(RecoveryAttempt.is_recovered.is_(True))
            .first()
        )

        recovered_count = recovered_row[0] if recovered_row else 0
        recovered_amount = recovered_row[1] if recovered_row and recovered_row[1] else 0.0

        recovery_rate = (recovered_count / total_count) if total_count > 0 else 0.0
        by_decision = get_by_decision_type(db_url)

        return {
            "total_attempts": total_count,
            "total_at_risk": float(total_at_risk),
            "total_recovered": float(recovered_amount),
            "recovered_count": recovered_count,
            "recovery_rate_pct": round(recovery_rate * 100.0, 2),
            "by_decision_type": by_decision,
        }


def get_all_attempts(limit: int = 1000, db_url: Optional[str] = None) -> List[Dict[str, Any]]:
    init_db(db_url)
    with get_session(db_url) as session:
        attempts = (
            session.query(RecoveryAttempt)
            .order_by(desc(RecoveryAttempt.created_at))
            .limit(limit)
            .all()
        )
        records = []
        for a in attempts:
            records.append({
                "id": a.id,
                "customer_id": a.customer_id,
                "subscription_id": a.subscription_id,
                "plan_amount": a.plan_amount,
                "payment_method": a.payment_method,
                "failure_reason": a.failure_reason,
                "customer_tenure_days": a.customer_tenure_days,
                "prior_failure_count": a.prior_failure_count,
                "prior_recovery_count": a.prior_recovery_count,
                "days_since_last_success": a.days_since_last_success,
                "recovery_probability": a.recovery_probability,
                "shap_features": a.get_shap_dict(),
                "decision": a.decision,
                "action_taken": a.action_taken,
                "razorpay_order_id": a.razorpay_order_id,
                "razorpay_payment_link": a.razorpay_payment_link,
                "outcome": a.outcome,
                "is_recovered": a.is_recovered,
                "recovered_amount": a.recovered_amount,
                "explanation": a.explanation,
                "created_at": a.created_at.isoformat() if a.created_at else None,
            })
        return records


def update_explanation(attempt_id: str, explanation: str, db_url: Optional[str] = None) -> None:
    init_db(db_url)
    with get_session(db_url) as session:
        attempt = session.query(RecoveryAttempt).filter(RecoveryAttempt.id == attempt_id).first()
        if attempt:
            attempt.explanation = explanation
