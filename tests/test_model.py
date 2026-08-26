import json
from pathlib import Path
from models.explain import explain_prediction
from models.train_recovery_model import train_and_evaluate


def test_model_held_out_roc_auc(tmp_path: Path):
    model_path = tmp_path / "test_recovery_model.joblib"
    features_path = tmp_path / "test_feature_columns.json"
    explainer_path = tmp_path / "test_shap_explainer.joblib"

    metrics = train_and_evaluate(
        data_path="data/failed_payments.csv",
        model_output_path=model_path,
        features_output_path=features_path,
        explainer_output_path=explainer_path,
    )

    assert metrics["roc_auc"] > 0.65, f"Held-out ROC-AUC is too low: {metrics['roc_auc']:.4f}"
    assert metrics["f1"] > 0.60, f"Held-out F1 is too low: {metrics['f1']:.4f}"
    assert model_path.exists()
    assert features_path.exists()
    assert explainer_path.exists()

    with open(features_path, "r", encoding="utf-8") as f:
        columns = json.load(f)
        assert isinstance(columns, list)
        assert len(columns) > 5


def test_explain_prediction_top_features():
    feature_dict = {
        "plan_amount": 999.0,
        "payment_method": "upi",
        "failure_reason": "bank_timeout",
        "customer_tenure_days": 365,
        "prior_failure_count": 1,
        "prior_recovery_count": 1,
        "days_since_last_success": 10,
    }

    result = explain_prediction(feature_dict, top_k=3)

    assert "recovery_probability" in result
    assert 0.0 <= result["recovery_probability"] <= 1.0
    assert result["predicted_label"] in (0, 1)

    top_features = result["top_features"]
    assert len(top_features) == 3

    for item in top_features:
        assert "feature" in item
        assert "shap_value" in item
        assert "direction" in item
        assert item["direction"] in ("positive", "negative")
        assert isinstance(item["shap_value"], float)


def test_explain_prediction_consistency_and_speed():
    feature_dict = {
        "plan_amount": 1499.0,
        "payment_method": "card",
        "failure_reason": "expired_card",
        "customer_tenure_days": 45,
        "prior_failure_count": 3,
        "prior_recovery_count": 0,
        "days_since_last_success": 40,
    }

    first_run = explain_prediction(feature_dict, top_k=3)
    second_run = explain_prediction(feature_dict, top_k=3)

    assert first_run["recovery_probability"] == second_run["recovery_probability"]
    assert [f["feature"] for f in first_run["top_features"]] == [f["feature"] for f in second_run["top_features"]]
