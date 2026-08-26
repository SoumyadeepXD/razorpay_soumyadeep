from pathlib import Path
from models.predictor import predict_recovery_probability, compute_shap_explanations, get_model_bundle
from models.train_model import train_and_evaluate


def test_model_training_and_metrics(tmp_path: Path):
    artifact_path = tmp_path / "test_model.joblib"
    metrics = train_and_evaluate(artifact_path=artifact_path)

    assert artifact_path.exists()
    assert metrics["roc_auc"] >= 0.70, f"Expected ROC-AUC >= 0.70, got {metrics['roc_auc']}"
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_predictor_probability_range():
    sample_features = {
        "plan_amount": 999.0,
        "payment_method": "upi_autopay",
        "failure_reason": "bank_technical_error",
        "customer_tenure_days": 300,
        "prior_failure_count": 1,
        "prior_recovery_count": 1,
        "days_since_last_success": 20,
    }

    prob = predict_recovery_probability(sample_features)
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0


def test_shap_explanation_structure():
    sample_features = {
        "plan_amount": 1499.0,
        "payment_method": "credit_card",
        "failure_reason": "card_expired",
        "customer_tenure_days": 120,
        "prior_failure_count": 2,
        "prior_recovery_count": 0,
        "days_since_last_success": 60,
    }

    shap_impacts = compute_shap_explanations(sample_features, top_k=4)

    assert len(shap_impacts) <= 4
    for item in shap_impacts:
        assert "feature" in item
        assert "shap_value" in item
        assert "direction" in item
        assert item["direction"] in ("positive", "negative")
