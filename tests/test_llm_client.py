from unittest.mock import patch
import pytest

from llm.ollama_client import generate
from llm.prompts import explanation_prompt, recovery_message_prompt


def test_explanation_prompt_structure():
    sample_shap = {
        "recovery_probability": 0.75,
        "top_features": [
            {"feature": "failure_reason_bank_timeout", "shap_value": 0.45, "direction": "positive"},
            {"feature": "prior_recovery_count", "shap_value": 0.30, "direction": "positive"},
            {"feature": "prior_failure_count", "shap_value": -0.20, "direction": "negative"},
        ],
    }

    prompt = explanation_prompt(sample_shap)
    assert "75.0%" in prompt
    assert "failure_reason_bank_timeout" in prompt
    assert "SHAP Feature Importances" in prompt


def test_recovery_message_prompt_structure():
    customer_context = {
        "subscription_id": "fake_sub_1001",
        "plan_amount": 999.0,
        "payment_method": "upi",
    }
    prompt = recovery_message_prompt(customer_context, failure_reason="insufficient_funds")

    assert "fake_sub_1001" in prompt
    assert "INR 999.00" in prompt
    assert "upi" in prompt
    assert "insufficient_funds" in prompt
    assert "[Payment Recovery Link]" in prompt


def test_ollama_client_mock_generate():
    with patch("requests.post") as mock_post:
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {
            "response": "Model predicted recovery based on positive prior recovery history."
        }

        output = generate("Test prompt")
        assert "Model predicted recovery" in output
