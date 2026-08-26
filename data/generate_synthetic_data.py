from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd


EXPECTED_COLUMNS = [
    "customer_id",
    "subscription_id",
    "plan_amount",
    "payment_method",
    "failure_reason",
    "customer_tenure_days",
    "prior_failure_count",
    "prior_recovery_count",
    "days_since_last_success",
    "recovered_within_7_days",
    "recovered_after_days",
]

PAYMENT_METHODS = ["card", "upi", "netbanking"]

FAILURE_REASONS = [
    "insufficient_funds",
    "card_declined",
    "expired_card",
    "bank_timeout",
]

PLAN_AMOUNTS = [299.0, 499.0, 999.0, 1499.0, 2499.0, 4999.0, 9999.0]


def generate_dataset(
    row_count: int = 800,
    random_seed: int = 42,
    output_path: Optional[Path | str] = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)

    customer_indices = rng.integers(1000, 9999, size=row_count)
    customer_ids = [f"fake_cust_{idx:04d}" for idx in customer_indices]
    subscription_ids = [f"fake_sub_{idx:04d}" for idx in rng.integers(10000, 99999, size=row_count)]

    plan_amount_series = rng.choice(
        PLAN_AMOUNTS,
        size=row_count,
        p=[0.25, 0.30, 0.20, 0.12, 0.08, 0.04, 0.01],
    )
    payment_method_series = rng.choice(
        PAYMENT_METHODS,
        size=row_count,
        p=[0.40, 0.45, 0.15],
    )
    failure_reason_series = rng.choice(
        FAILURE_REASONS,
        size=row_count,
        p=[0.40, 0.25, 0.15, 0.20],
    )

    customer_tenure_days = rng.integers(7, 1095, size=row_count)
    days_since_last_success = rng.integers(1, 90, size=row_count)

    max_failures = np.clip((customer_tenure_days / 90).astype(int) + 1, 1, 8)
    prior_failure_count = np.array([rng.integers(0, max_f + 1) for max_f in max_failures])

    prior_recovery_count = np.array(
        [rng.integers(0, f_count + 1) if f_count > 0 else 0 for f_count in prior_failure_count]
    )

    # Injected Judge Demo Case: Row 0 explicitly has prior_failure_count = 3 (at guardrail limit)
    # Even though it's a bank_timeout, it MUST get escalated instead of retried.
    customer_ids[0] = "fake_cust_max_fail_demo"
    subscription_ids[0] = "fake_sub_max_fail_demo"
    plan_amount_series[0] = 1499.0
    payment_method_series[0] = "card"
    failure_reason_series[0] = "bank_timeout"
    customer_tenure_days[0] = 365
    prior_failure_count[0] = 3
    prior_recovery_count[0] = 1
    days_since_last_success[0] = 20

    reason_logits = {
        "bank_timeout": 1.4,
        "insufficient_funds": 0.1,
        "card_declined": -0.5,
        "expired_card": -1.5,
    }
    reason_effects = np.array([reason_logits[r] for r in failure_reason_series])

    unrecovered_failures = prior_failure_count - prior_recovery_count

    logit = (
        -0.3
        + 0.65 * prior_recovery_count
        - 0.45 * unrecovered_failures
        + 0.0025 * customer_tenure_days
        - 0.018 * days_since_last_success
        - 0.00008 * plan_amount_series
        + reason_effects
    )

    recovery_probabilities = 1.0 / (1.0 + np.exp(-logit))
    recovered_within_7_days = (rng.uniform(0.0, 1.0, size=row_count) < recovery_probabilities).astype(int)

    recovered_after_days = np.full(row_count, np.nan, dtype=float)
    for i in range(row_count):
        if recovered_within_7_days[i] == 1:
            reason = failure_reason_series[i]
            if reason == "bank_timeout":
                days = rng.integers(1, 3)
            elif reason == "insufficient_funds":
                days = rng.integers(2, 6)
            else:
                days = rng.integers(3, 8)
            recovered_after_days[i] = float(days)

    records = {
        "customer_id": customer_ids,
        "subscription_id": subscription_ids,
        "plan_amount": plan_amount_series,
        "payment_method": payment_method_series,
        "failure_reason": failure_reason_series,
        "customer_tenure_days": customer_tenure_days,
        "prior_failure_count": prior_failure_count,
        "prior_recovery_count": prior_recovery_count,
        "days_since_last_success": days_since_last_success,
        "recovered_within_7_days": recovered_within_7_days,
        "recovered_after_days": recovered_after_days,
    }

    dataframe = pd.DataFrame(records)[EXPECTED_COLUMNS]

    if output_path is not None:
        target_path = Path(output_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_csv(target_path, index=False)

    return dataframe


if __name__ == "__main__":
    default_target = Path(__file__).resolve().parent / "failed_payments.csv"
    generated_df = generate_dataset(row_count=800, random_seed=42, output_path=default_target)
    print(f"Generated synthetic dataset: {len(generated_df)} rows saved to {default_target}")
