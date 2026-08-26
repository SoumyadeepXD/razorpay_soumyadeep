import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from models.train_recovery_model import preprocess_data, train_and_evaluate

_MODEL_CACHE: Optional[XGBClassifier] = None
_FEATURE_COLUMNS_CACHE: Optional[List[str]] = None
_EXPLAINER_CACHE: Optional[shap.TreeExplainer] = None


def load_model_and_explainer(
    model_path: Path | str = "models/recovery_model.joblib",
    features_path: Path | str = "models/feature_columns.json",
    explainer_path: Path | str = "models/shap_explainer.joblib",
) -> tuple[XGBClassifier, List[str], shap.TreeExplainer]:
    global _MODEL_CACHE, _FEATURE_COLUMNS_CACHE, _EXPLAINER_CACHE

    if _MODEL_CACHE is not None and _FEATURE_COLUMNS_CACHE is not None and _EXPLAINER_CACHE is not None:
        return _MODEL_CACHE, _FEATURE_COLUMNS_CACHE, _EXPLAINER_CACHE

    m_path = Path(model_path)
    f_path = Path(features_path)
    e_path = Path(explainer_path)

    if not m_path.exists() or not f_path.exists() or not e_path.exists():
        train_and_evaluate(
            model_output_path=m_path,
            features_output_path=f_path,
            explainer_output_path=e_path,
        )

    _MODEL_CACHE = joblib.load(m_path)

    with open(f_path, "r", encoding="utf-8") as f:
        _FEATURE_COLUMNS_CACHE = json.load(f)

    _EXPLAINER_CACHE = joblib.load(e_path)

    return _MODEL_CACHE, _FEATURE_COLUMNS_CACHE, _EXPLAINER_CACHE


def explain_prediction(
    feature_dict: Dict[str, Any],
    top_k: int = 3,
    model_path: Path | str = "models/recovery_model.joblib",
    features_path: Path | str = "models/feature_columns.json",
    explainer_path: Path | str = "models/shap_explainer.joblib",
) -> Dict[str, Any]:
    model, feature_columns, explainer = load_model_and_explainer(
        model_path=model_path,
        features_path=features_path,
        explainer_path=explainer_path,
    )

    input_df = pd.DataFrame([feature_dict])
    X, _ = preprocess_data(input_df, feature_columns=feature_columns)

    prob = float(model.predict_proba(X)[0, 1])
    predicted_label = int(prob >= 0.50)

    raw_shap = explainer.shap_values(X)
    if isinstance(raw_shap, list):
        sample_shap = raw_shap[1][0]
    elif len(raw_shap.shape) == 2:
        sample_shap = raw_shap[0]
    elif len(raw_shap.shape) == 3:
        sample_shap = raw_shap[0, :, 1]
    else:
        sample_shap = np.array(raw_shap).flatten()

    all_shap_dict: Dict[str, float] = {}
    impact_list: List[Dict[str, Any]] = []

    for name, val in zip(feature_columns, sample_shap):
        f_val = float(val)
        all_shap_dict[name] = round(f_val, 4)
        impact_list.append({
            "feature": name,
            "shap_value": round(f_val, 4),
            "abs_impact": abs(f_val),
            "direction": "positive" if f_val >= 0 else "negative",
        })

    impact_list.sort(key=lambda x: x["abs_impact"], reverse=True)
    top_contributing_features = [
        {
            "feature": item["feature"],
            "shap_value": item["shap_value"],
            "direction": item["direction"],
        }
        for item in impact_list[:top_k]
    ]

    return {
        "recovery_probability": round(prob, 4),
        "predicted_label": predicted_label,
        "top_features": top_contributing_features,
        "shap_values": all_shap_dict,
    }
