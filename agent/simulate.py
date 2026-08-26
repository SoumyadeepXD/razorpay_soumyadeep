import logging
from pathlib import Path
from typing import Any, Dict
import numpy as np
import pandas as pd

from agent.guardrails import default_guardrails, DECISION_RETRY_NOW, DECISION_RETRY_SCHEDULED, DECISION_ESCALATE
from integrations.razorpay_client import create_recovery_order, create_payment_link
from ledger.store import init_db, write_attempt
from models.explain import explain_prediction

logger = logging.getLogger(__name__)


def run_batch_simulation(
    csv_path: Path | str = "data/failed_payments.csv",
    db_url: str | None = None,
) -> Dict[str, Any]:
    data_file = Path(csv_path)
    if not data_file.exists():
        from data.generate_synthetic_data import generate_dataset

        generate_dataset(row_count=800, random_seed=42, output_path=data_file)

    init_db(db_url)
    df = pd.read_csv(data_file)

    total_rows = len(df)
    total_volume_at_risk = float(df["plan_amount"].sum())

    agent_recovered_count = 0
    agent_recovered_amount = 0.0

    naive_recovered_count = 0
    naive_recovered_amount = 0.0

    decision_counts = {DECISION_RETRY_NOW: 0, DECISION_RETRY_SCHEDULED: 0, DECISION_ESCALATE: 0}

    # Process all events in batch
    for _, row in df.iterrows():
        event = row.to_dict()
        plan_amount = float(event["plan_amount"])
        failure_reason = str(event["failure_reason"])
        recovered_ground_truth = int(event["recovered_within_7_days"])
        recovered_days = float(event.get("recovered_after_days", np.nan))

        try:
            # 1. Diagnose (ML scoring + fast SHAP without per-row LLM call)
            feature_dict = {
                "plan_amount": plan_amount,
                "payment_method": event["payment_method"],
                "failure_reason": failure_reason,
                "customer_tenure_days": event["customer_tenure_days"],
                "prior_failure_count": event["prior_failure_count"],
                "prior_recovery_count": event["prior_recovery_count"],
                "days_since_last_success": event["days_since_last_success"],
            }
            shap_output = explain_prediction(feature_dict, top_k=3)
            recovery_prob = shap_output["recovery_probability"]

            # 2. Decide (Deterministic guardrails)
            guardrail_res = default_guardrails.evaluate(
                recovery_probability=recovery_prob,
                prior_failure_count=event["prior_failure_count"],
                failure_reason=failure_reason,
                plan_amount=plan_amount,
            )
            decision = guardrail_res["decision"]
            decision_counts[decision] = decision_counts.get(decision, 0) + 1

            # 3. Act (Execute via Razorpay integration with timeout safety)
            order_id = None
            payment_link = None
            action_taken = ""

            if decision == DECISION_RETRY_NOW:
                order_id = create_recovery_order(
                    amount=plan_amount,
                    notes={"customer_id": event["customer_id"], "strategy": "retry_now"},
                )
                action_taken = "razorpay_immediate_retry"

            elif decision == DECISION_RETRY_SCHEDULED:
                order_id = create_recovery_order(
                    amount=plan_amount,
                    notes={
                        "customer_id": event["customer_id"],
                        "strategy": "retry_scheduled",
                        "cooldown_hours": guardrail_res["delay_hours"],
                    },
                )
                action_taken = f"razorpay_scheduled_retry_{guardrail_res['delay_hours']}h"

            else:  # ESCALATE
                payment_link = create_payment_link(
                    amount=plan_amount,
                    description=f"Payment recovery link for {event['subscription_id']}",
                    customer_id=event["customer_id"],
                )
                action_taken = "razorpay_payment_link_escalation"

            # 4. Determine Agent Outcome
            agent_is_recovered = False
            if decision == DECISION_RETRY_NOW:
                agent_is_recovered = (recovered_ground_truth == 1) and (
                    recovered_days <= 3.0 or np.isnan(recovered_days)
                )
            elif decision == DECISION_RETRY_SCHEDULED:
                agent_is_recovered = (recovered_ground_truth == 1)
            elif decision == DECISION_ESCALATE:
                agent_is_recovered = (recovered_ground_truth == 1)

            agent_outcome = "recovered" if agent_is_recovered else "failed"
            agent_amount = plan_amount if agent_is_recovered else 0.0

            if agent_is_recovered:
                agent_recovered_count += 1
                agent_recovered_amount += agent_amount

            # 5. Determine Naive Baseline Outcome
            naive_is_recovered = False
            if failure_reason in ("expired_card", "card_declined"):
                naive_is_recovered = False
            elif failure_reason == "insufficient_funds":
                naive_is_recovered = (recovered_ground_truth == 1) and (recovered_days <= 1.0)
            else:  # bank_timeout
                naive_is_recovered = (recovered_ground_truth == 1)

            if naive_is_recovered:
                naive_recovered_count += 1
                naive_recovered_amount += plan_amount

            # 6. Log to Ledger
            record_data = {
                "customer_id": event["customer_id"],
                "subscription_id": event["subscription_id"],
                "plan_amount": plan_amount,
                "payment_method": event["payment_method"],
                "failure_reason": failure_reason,
                "customer_tenure_days": event["customer_tenure_days"],
                "prior_failure_count": event["prior_failure_count"],
                "prior_recovery_count": event["prior_recovery_count"],
                "days_since_last_success": event["days_since_last_success"],
                "recovery_probability": recovery_prob,
                "shap_features": shap_output,
                "decision": decision,
                "action_taken": action_taken,
                "razorpay_order_id": order_id,
                "razorpay_payment_link": payment_link,
                "outcome": agent_outcome,
                "is_recovered": agent_is_recovered,
                "recovered_amount": agent_amount,
                "explanation": None,
            }
            write_attempt(record_data, db_url=db_url)

        except Exception as row_err:
            logger.error("Error processing row for customer %s: %s", event.get("customer_id"), row_err)
            # Log as failed attempt without crashing batch
            write_attempt(
                {
                    "customer_id": event.get("customer_id", "unknown"),
                    "subscription_id": event.get("subscription_id", "unknown"),
                    "plan_amount": plan_amount,
                    "payment_method": event.get("payment_method", "unknown"),
                    "failure_reason": failure_reason,
                    "recovery_probability": 0.0,
                    "decision": DECISION_ESCALATE,
                    "action_taken": "error_fallback_escalate",
                    "outcome": "failed",
                    "is_recovered": False,
                    "recovered_amount": 0.0,
                },
                db_url=db_url,
            )

    # Summary Statistics
    agent_recovery_rate = (agent_recovered_count / total_rows * 100) if total_rows > 0 else 0.0
    naive_recovery_rate = (naive_recovered_count / total_rows * 100) if total_rows > 0 else 0.0
    uplift_pct = (
        ((agent_recovery_rate - naive_recovery_rate) / naive_recovery_rate * 100.0)
        if naive_recovery_rate > 0
        else 0.0
    )
    uplift_amount = agent_recovered_amount - naive_recovered_amount

    results = {
        "total_failures_processed": total_rows,
        "total_volume_at_risk": total_volume_at_risk,
        "agent_recovered_count": agent_recovered_count,
        "agent_recovered_amount": agent_recovered_amount,
        "agent_recovery_rate_pct": round(agent_recovery_rate, 2),
        "naive_recovered_count": naive_recovered_count,
        "naive_recovered_amount": naive_recovered_amount,
        "naive_recovery_rate_pct": round(naive_recovery_rate, 2),
        "uplift_pct": round(uplift_pct, 2),
        "uplift_amount": round(uplift_amount, 2),
        "decision_distribution": decision_counts,
    }

    return results


if __name__ == "__main__":
    metrics = run_batch_simulation()

    print("=" * 64)
    print("       AI REVENUE RECOVERY AGENT — BATCH SIMULATION RUN       ")
    print("=" * 64)
    print(f"Total Failed Invoices Processed : {metrics['total_failures_processed']}")
    print(f"Total Revenue at Risk           : INR {metrics['total_volume_at_risk']:,.2f}")
    print("-" * 64)
    print("RECOVERY PERFORMANCE COMPARISON:")
    print(f"  Naive Baseline Recovery Rate  : {metrics['naive_recovery_rate_pct']:.2f}% (INR {metrics['naive_recovered_amount']:,.2f})")
    print(f"  AI Agent Recovery Rate        : {metrics['agent_recovery_rate_pct']:.2f}% (INR {metrics['agent_recovered_amount']:,.2f})")
    print(f"  Absolute Recovery Uplift      : +{metrics['uplift_pct']:.2f}%")
    print(f"  Net Recovered Value Added     : +INR {metrics['uplift_amount']:,.2f}")
    print("-" * 64)
    print("DECISION BREAKDOWN:")
    for decision_type, count in metrics["decision_distribution"].items():
        pct = (count / metrics["total_failures_processed"] * 100) if metrics["total_failures_processed"] > 0 else 0
        print(f"  - {decision_type:<20} : {count:>4} ({pct:>5.1f}%)")
    print("=" * 64)
