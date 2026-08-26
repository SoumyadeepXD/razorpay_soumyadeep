import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import shap

NUMERICAL_COLUMNS = [
    "plan_amount",
    "customer_tenure_days",
    "prior_failure_count",
    "prior_recovery_count",
    "days_since_last_success",
]

CATEGORICAL_COLUMNS = [
    "payment_method",
    "failure_reason",
]

TARGET_COLUMN = "recovered_within_7_days"


def preprocess_data(
    df: pd.DataFrame,
    feature_columns: List[str] | None = None,
) -> Tuple[pd.DataFrame, List[str]]:
    encoded_df = pd.get_dummies(
        df[NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS],
        columns=CATEGORICAL_COLUMNS,
        dtype=float,
    )

    if feature_columns is not None:
        for col in feature_columns:
            if col not in encoded_df.columns:
                encoded_df[col] = 0.0
        encoded_df = encoded_df[feature_columns]
    else:
        feature_columns = sorted(encoded_df.columns.tolist())
        encoded_df = encoded_df[feature_columns]

    return encoded_df, feature_columns


def train_and_evaluate(
    data_path: Path | str = "data/failed_payments.csv",
    model_output_path: Path | str = "models/recovery_model.joblib",
    features_output_path: Path | str = "models/feature_columns.json",
    explainer_output_path: Path | str = "models/shap_explainer.joblib",
) -> Dict[str, Any]:
    data_file = Path(data_path)
    if not data_file.exists():
        from data.generate_synthetic_data import generate_dataset

        generate_dataset(row_count=800, random_seed=42, output_path=data_file)

    df = pd.read_csv(data_file)
    X, feature_columns = preprocess_data(df)
    y = df[TARGET_COLUMN].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred_binary = (y_pred_proba >= 0.50).astype(int)

    precision = float(precision_score(y_test, y_pred_binary, zero_division=0))
    recall = float(recall_score(y_test, y_pred_binary, zero_division=0))
    f1 = float(f1_score(y_test, y_pred_binary, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_pred_proba))
    accuracy = float(accuracy_score(y_test, y_pred_binary))

    print("Held-out Test Evaluation Metrics (20% split):")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {roc_auc:.4f}")
    print(f"  Accuracy  : {accuracy:.4f}")

    # Build TreeExplainer for SHAP explanations
    explainer = shap.TreeExplainer(model)

    # Save artifacts
    model_path = Path(model_output_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    features_path = Path(features_output_path)
    features_path.parent.mkdir(parents=True, exist_ok=True)
    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(feature_columns, f, indent=2)

    explainer_path = Path(explainer_output_path)
    explainer_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(explainer, explainer_path)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "accuracy": accuracy,
        "feature_columns": feature_columns,
    }


if __name__ == "__main__":
    train_and_evaluate()
