from pathlib import Path
import pandas as pd
from scipy.stats import pearsonr

from data.generate_synthetic_data import (
    EXPECTED_COLUMNS,
    PAYMENT_METHODS,
    FAILURE_REASONS,
    generate_dataset,
)


def test_dataset_column_names_and_categories():
    df = generate_dataset(row_count=800, random_seed=42)
    assert list(df.columns) == EXPECTED_COLUMNS
    assert len(df) == 800

    assert set(df["payment_method"].unique()).issubset(set(PAYMENT_METHODS))
    assert set(df["failure_reason"].unique()).issubset(set(FAILURE_REASONS))


def test_no_unexpected_nulls():
    df = generate_dataset(row_count=800, random_seed=42)

    required_non_null_columns = [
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
    ]

    for column in required_non_null_columns:
        assert df[column].isna().sum() == 0, f"Unexpected null values found in column: {column}"

    recovered_mask = df["recovered_within_7_days"] == 1
    unrecovered_mask = df["recovered_within_7_days"] == 0

    assert df.loc[recovered_mask, "recovered_after_days"].isna().sum() == 0
    assert df.loc[unrecovered_mask, "recovered_after_days"].isna().sum() == unrecovered_mask.sum()

    recovered_days = df.loc[recovered_mask, "recovered_after_days"]
    assert (recovered_days >= 1.0).all()
    assert (recovered_days <= 7.0).all()


def test_prior_recovery_count_groupby_mean_correlation():
    df = generate_dataset(row_count=800, random_seed=42)

    # Groupby mean check
    mean_recovery_by_prior = df.groupby("prior_recovery_count")["recovered_within_7_days"].mean()

    # Recovery rate with prior recoveries should be strictly higher than with 0 prior recoveries
    assert mean_recovery_by_prior.loc[mean_recovery_by_prior.index > 0].mean() > mean_recovery_by_prior.loc[0]

    # Pearson correlation check
    corr, p_value = pearsonr(df["prior_recovery_count"], df["recovered_within_7_days"])
    assert corr > 0.15, f"Expected positive correlation, got {corr:.4f}"
    assert p_value < 0.01


def test_customer_tenure_correlation():
    df = generate_dataset(row_count=800, random_seed=42)
    corr, _ = pearsonr(df["customer_tenure_days"], df["recovered_within_7_days"])
    assert corr > 0.05, f"Expected positive tenure correlation, got {corr:.4f}"


def test_synthetic_csv_file_on_disk():
    target_path = Path(__file__).resolve().parent.parent / "data" / "failed_payments.csv"
    if not target_path.exists():
        generate_dataset(row_count=800, random_seed=42, output_path=target_path)

    assert target_path.exists()
    loaded_df = pd.read_csv(target_path)

    assert len(loaded_df) == 800
    assert list(loaded_df.columns) == EXPECTED_COLUMNS
    assert loaded_df["customer_id"].str.startswith("fake_cust_").all()
    assert loaded_df["subscription_id"].str.startswith("fake_sub_").all()
