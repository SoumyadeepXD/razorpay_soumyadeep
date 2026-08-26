from pathlib import Path
from typing import Dict, Any, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
import shap

from config import config
from data.generate_synthetic_data import generate_dataset

NUMERICAL_FEATURES = [
    "plan_amount",
    "customer_tenure_days",
    "prior_failure_count",
    "prior_recovery_count",
    "days_since_last_success",
    "prior_recovery_rate",
]

CATEGORICAL_FEATURES = [
    "payment_method",
    "failure_reason",
]

TARGET_COLUMN = "recovered_within_7_days"


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    features_df = df.copy()
    features_df["prior_recovery_rate"] = features_df["prior_recovery_count"] / (
        features_df["prior_failure_count"] + 1.0
    )
    return features_df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]


def build_pipeline() -> Tuple[Pipeline, ColumnTransformer, XGBClassifier]:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )

    classifier = XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
    )

    full_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    return full_pipeline, preprocessor, classifier


def train_and_evaluate(
    data_path: Path = config.DATA_PATH,
    artifact_path: Path = config.MODEL_ARTIFACT_PATH,
) -> Dict[str, Any]:
    if not data_path.exists():
        generate_dataset(row_count=800, random_seed=42, output_path=data_path)

    df = pd.read_csv(data_path)
    X = prepare_features(df)
    y = df[TARGET_COLUMN].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipeline, preprocessor, classifier = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred_binary = (y_pred_proba >= 0.50).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_pred_proba)),
        "accuracy": float(accuracy_score(y_test, y_pred_binary)),
        "precision": float(precision_score(y_test, y_pred_binary, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred_binary, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred_binary, zero_division=0)),
    }

    # Extract transformed feature names for SHAP
    preprocessor_fitted = pipeline.named_steps["preprocessor"]
    cat_encoder = preprocessor_fitted.named_transformers_["cat"]
    cat_encoded_feature_names = cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    all_feature_names = NUMERICAL_FEATURES + cat_encoded_feature_names

    # Background sample for SHAP
    X_train_transformed = preprocessor_fitted.transform(X_train)
    shap_explainer = shap.TreeExplainer(
        pipeline.named_steps["classifier"],
        data=X_train_transformed[:100],
    )

    artifact_bundle = {
        "pipeline": pipeline,
        "preprocessor": preprocessor_fitted,
        "classifier": pipeline.named_steps["classifier"],
        "feature_names": all_feature_names,
        "shap_explainer": shap_explainer,
        "metrics": metrics,
    }

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact_bundle, artifact_path)

    return metrics


if __name__ == "__main__":
    result_metrics = train_and_evaluate()
    print(f"Model successfully trained and saved to {config.MODEL_ARTIFACT_PATH}")
    for metric_name, value in result_metrics.items():
        print(f"  {metric_name}: {value:.4f}")
