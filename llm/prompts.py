from typing import Any, Dict


def explanation_prompt(shap_features: Dict[str, Any]) -> str:
    top_features = shap_features.get("top_features", [])
    feature_lines = []
    for item in top_features:
        name = item.get("feature", "unknown")
        val = item.get("shap_value", 0.0)
        direction = item.get("direction", "neutral")
        feature_lines.append(f"- {name}: {direction} impact (SHAP value: {val:+.4f})")

    features_str = "\n".join(feature_lines) if feature_lines else "No specific dominant features recorded."
    prob = shap_features.get("recovery_probability", 0.0)

    return f"""You are a risk operations analyst explaining payment failure model predictions for an audit log.
Explain in one concise, professional paragraph why the machine learning model predicted a {prob:.1%} recovery probability based strictly on the SHAP feature importances below.

SHAP Feature Importances:
{features_str}

Guidelines:
- Tone: Professional, objective, brief.
- Length: Exactly one paragraph (2-3 sentences).
- Do NOT invent facts, customer names, or external reasons not provided in the SHAP importances.
- Do NOT include greetings, titles, or bullet points. Output only the plain-text paragraph.
"""


def recovery_message_prompt(customer_context: Dict[str, Any], failure_reason: str) -> str:
    amount = customer_context.get("plan_amount", 0.0)
    method = customer_context.get("payment_method", "payment method")
    subscription_id = customer_context.get("subscription_id", "subscription")

    return f"""You are a customer support agent drafting a short recovery nudge for a failed recurring payment.
Draft a brief, polite, and professional notification message to the customer regarding their subscription.

Payment Details:
- Subscription Reference: {subscription_id}
- Amount: INR {amount:.2f}
- Payment Method: {method}
- Failure Reason: {failure_reason}

Guidelines:
- Tone: Professional, empathetic, clear.
- Length: Under 50 words.
- Clearly notify the customer about the payment failure and ask them to verify their {method} or retry.
- Include the exact placeholder link: [Payment Recovery Link]
- Do NOT invent discounts, specific bank names, or facts not mentioned in the context.
- Output ONLY the message body (no subject lines or greeting headers).
"""
