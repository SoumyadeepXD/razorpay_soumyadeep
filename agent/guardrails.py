from dataclasses import dataclass
from typing import Any, Dict, Optional

DECISION_RETRY_NOW = "retry_now"
DECISION_RETRY_SCHEDULED = "retry_scheduled"
DECISION_ESCALATE = "escalate"


@dataclass(frozen=True)
class RecoveryGuardrails:
    max_retries: int = 3
    cooldown_hours: int = 24
    escalate_below_probability: float = 0.30
    high_recovery_threshold: float = 0.70

    def evaluate(
        self,
        recovery_probability: float,
        prior_failure_count: int,
        failure_reason: str,
        plan_amount: float = 0.0,
    ) -> Dict[str, Any]:
        # Guardrail 1: Retry budget exhausted
        if prior_failure_count >= self.max_retries:
            return {
                "decision": DECISION_ESCALATE,
                "delay_hours": 0,
                "reasoning": f"Prior failure count ({prior_failure_count}) reached or exceeded maximum retry limit ({self.max_retries}).",
            }

        # Guardrail 2: Score below minimal recovery threshold
        if recovery_probability < self.escalate_below_probability:
            return {
                "decision": DECISION_ESCALATE,
                "delay_hours": 0,
                "reasoning": f"Recovery likelihood ({recovery_probability:.1%}) is below escalation threshold ({self.escalate_below_probability:.1%}).",
            }

        # Guardrail 3: Hard credential / mandate failures that cannot be retried automatically
        if failure_reason in ("card_declined", "expired_card"):
            return {
                "decision": DECISION_ESCALATE,
                "delay_hours": 0,
                "reasoning": f"Non-transient failure reason ({failure_reason}) requires customer intervention / alternate payment link.",
            }

        # Guardrail 4: Transient bank timeouts
        if failure_reason == "bank_timeout":
            if prior_failure_count == 0:
                return {
                    "decision": DECISION_RETRY_NOW,
                    "delay_hours": 0,
                    "reasoning": "First-time transient bank timeout qualifies for immediate retry.",
                }
            return {
                "decision": DECISION_RETRY_SCHEDULED,
                "delay_hours": self.cooldown_hours,
                "reasoning": f"Subsequent bank timeout scheduled with {self.cooldown_hours}h cooldown window.",
            }

        # Guardrail 5: Insufficient funds with viable probability
        if failure_reason == "insufficient_funds":
            if recovery_probability >= self.high_recovery_threshold:
                return {
                    "decision": DECISION_RETRY_SCHEDULED,
                    "delay_hours": self.cooldown_hours,
                    "reasoning": f"High recovery score ({recovery_probability:.1%}) for insufficient funds; scheduled after {self.cooldown_hours}h cooldown.",
                }
            return {
                "decision": DECISION_ESCALATE,
                "delay_hours": 0,
                "reasoning": f"Insufficient funds with moderate/low score ({recovery_probability:.1%}) escalated to prevent repeated bounce fees.",
            }

        # Default rule
        if recovery_probability >= self.escalate_below_probability:
            return {
                "decision": DECISION_RETRY_SCHEDULED,
                "delay_hours": self.cooldown_hours,
                "reasoning": "Viable score scheduled for standard retry window.",
            }

        return {
            "decision": DECISION_ESCALATE,
            "delay_hours": 0,
            "reasoning": "Unclassified scenario defaulted to escalation.",
        }


default_guardrails = RecoveryGuardrails()
