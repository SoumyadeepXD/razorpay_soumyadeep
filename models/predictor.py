from pathlib import Path
from typing import Dict, Any, List, Optional
import joblib
import numpy as np
import pandas as pd

from config import config
from models.train_model import prepare_features, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, train_and_evaluate

_CACHED_MODEL_BUNDLE: Optional[Dict[str, Any]] = None


def get_model_bundle(artifact_path: Path = config.MODEL_ARTIFACT_PATH) -> Dict[str, Any]:
    global _CACHED_MODEL_BUNDLE
    if _CACHED_MODEL_BUNDLE is not None:
        return _CACHED_MODEL_BUNDLE

    if not artifact_path.exists():
        train_and_evaluate(artifact_path=artifact_path)

    _CACHED_MODEL_BUNDLE = joblib.load(artifact_path)
    return _CACHED_MODEL_BUNDLE


def predict_recovery_probability(
    payment_features: Dict[str, Any],
    artifact_path: Path = config.MODEL_ARTIFACT_PATH,
) -> float:
    bundle = get_model_bundle(artifact_path)
    pipeline = bundle["pipeline"]

    input_df = pd.DataFrame([payment_features])
    prepared_df = prepare_features(input_df)

    probabilities = pipeline.predict_proba(prepared_df)
    return float(probabilities[0, 1])


def compute_shap_explanations(
    payment_features: Dict[str, Any],
    top_k: int = 4,
    artifact_path: Path = config.MODEL_ARTIFACT_PATH,
) -> List[Dict[str, Any]]:
    bundle = get_model_bundle(artifact_path)
    preprocessor = bundle["preprocessor"]
    shap_explainer = bundle["shap_explainer"]
    feature_names = bundle["feature_names"]

    input_df = pd.DataFrame([payment_features])
    prepared_df = prepare_features(input_df)
    transformed_features = preprocessor.transform(prepared_df)

    shap_values = shap_explainer.shap_values(transformed_features)

    # In binary classification, shap_values can be 1D or 2D
    if isinstance(shap_values, list):
        sample_shap = shap_values[1][0]
    elif len(shap_values.shape) == 2:
        sample_shap = shap_values[0]
    elif len(shap_values.shape) == 3:
        sample_shap = shap_values[0, :, 1]
    else:
        sample_shap = np.array(shap_values).flatten()

    impacts = []
    for name, value in zip(feature_names, sample_shap):
        impacts.append({
            "feature": name,
            "shap_value": float(value),
            "abs_impact": float(abs(value)),
            "direction": "positive" if value >= 0 else "negative",
        })

    impacts.sort(key=lambda x: x["abs_impact"], reverse=True)
    return impacts[:top_k]
