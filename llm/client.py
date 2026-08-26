import logging
from typing import Any, Dict, List, Optional
import requests

from config import config
from llm.prompts import EXPLANATION_PROMPT, CUSTOMER_MESSAGE_PROMPT, format_shap_drivers

logger = logging.getLogger(__name__)


class OllamaClient:
    def __init__(
        self,
        base_url: str = config.OLLAMA_BASE_URL,
        primary_model: str = config.OLLAMA_MODEL,
        fallback_model: str = config.OLLAMA_FALLBACK_MODEL,
        timeout_seconds: float = config.OLLAMA_TIMEOUT_SECONDS,
    ):
        self.base_url = base_url.rstrip("/")
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.timeout_seconds = timeout_seconds

    def _generate(self, prompt: str, model: Optional[str] = None) -> Optional[str]:
        target_model = model or self.primary_model
        endpoint = f"{self.base_url}/api/generate"
        payload = {
            "model": target_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 150,
            },
        }

        try:
            response = requests.post(endpoint, json=payload, timeout=self.timeout_seconds)
            if response.status_code == 200:
                data = response.json()
                raw_text = data.get("response", "").strip()
                if raw_text:
                    return raw_text
            logger.warning(
                "Ollama primary model %s returned status %d", target_model, response.status_code
            )
        except (requests.exceptions.RequestException, requests.exceptions.Timeout) as err:
            logger.warning("Ollama connection error for model %s: %s", target_model, str(err))

        # Fallback to secondary model if primary fails
        if target_model != self.fallback_model and self.fallback_model:
            try:
                fallback_payload = {**payload, "model": self.fallback_model}
                fallback_resp = requests.post(
                    endpoint, json=fallback_payload, timeout=self.timeout_seconds
                )
                if fallback_resp.status_code == 200:
                    return fallback_resp.json().get("response", "").strip()
            except (requests.exceptions.RequestException, requests.exceptions.Timeout):
                logger.warning("Ollama fallback model %s also failed.", self.fallback_model)

        return None

    def explain_recovery_likelihood(
        self,
        payment_context: Dict[str, Any],
        shap_features: List[Dict[str, Any]],
    ) -> str:
        shap_text = format_shap_drivers(shap_features)
        prompt = EXPLANATION_PROMPT.format(
            plan_amount=payment_context.get("plan_amount", 0.0),
            payment_method=payment_context.get("payment_method", "unknown"),
            failure_reason=payment_context.get("failure_reason", "unknown"),
            model_score=payment_context.get("model_score", 0.0),
            customer_tenure_days=payment_context.get("customer_tenure_days", 0),
            prior_failure_count=payment_context.get("prior_failure_count", 0),
            prior_recovery_count=payment_context.get("prior_recovery_count", 0),
            shap_drivers=shap_text,
        )

        generated_text = self._generate(prompt)
        if generated_text:
            return generated_text

        # Safe deterministic fallback when Ollama is offline
        score = payment_context.get("model_score", 0.0)
        reason = payment_context.get("failure_reason", "technical failure")
        tenure = payment_context.get("customer_tenure_days", 0)
        return (
            f"The payment failed due to {reason}. Given the customer's tenure of {tenure} days and "
            f"historical recovery patterns, the model estimates a {score:.1%} probability of successful recovery."
        )

    def draft_customer_message(
        self,
        payment_context: Dict[str, Any],
        decision: str,
    ) -> str:
        prompt = CUSTOMER_MESSAGE_PROMPT.format(
            plan_amount=payment_context.get("plan_amount", 0.0),
            payment_method=payment_context.get("payment_method", "unknown"),
            failure_reason=payment_context.get("failure_reason", "unknown"),
            decision=decision,
        )

        generated_text = self._generate(prompt)
        if generated_text:
            return generated_text

        # Safe deterministic fallback
        amount = payment_context.get("plan_amount", 0.0)
        reason = payment_context.get("failure_reason", "")
        if "insufficient" in reason:
            action_advice = "Please ensure sufficient balance in your account before our next retry."
        elif "expired" in reason or "mandate" in reason:
            action_advice = "Please update your payment method to keep your subscription active."
        else:
            action_advice = "Please review your payment details or complete payment via the secure link."

        return (
            f"Your recurring subscription payment of INR {amount:.2f} could not be processed. "
            f"{action_advice} Retry or update here: [Secure Recovery Link]"
        )


ollama_client = OllamaClient()
