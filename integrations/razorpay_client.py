import logging
import uuid
from typing import Any, Dict, Optional
import razorpay

from config import config

logger = logging.getLogger(__name__)


class RazorpayClientWrapper:
    def __init__(
        self,
        key_id: str = config.RAZORPAY_KEY_ID,
        key_secret: str = config.RAZORPAY_KEY_SECRET,
        simulation_mode: bool = config.RAZORPAY_SIMULATION_MODE,
    ):
        self.key_id = key_id
        self.key_secret = key_secret
        self.simulation_mode = simulation_mode
        self._client: Optional[razorpay.Client] = None

        if not self.simulation_mode:
            try:
                self._client = razorpay.Client(auth=(self.key_id, self.key_secret))
            except Exception as err:
                logger.warning("Could not initialize Razorpay live SDK client: %s. Using simulation mode.", err)
                self.simulation_mode = True

    def create_recovery_order(
        self,
        amount: float,
        currency: str = "INR",
        notes: Optional[Dict[str, Any]] = None,
    ) -> str:
        amount_paise = int(amount * 100)
        default_notes = {"source": "ai_revenue_recovery_agent"}
        if notes:
            default_notes.update(notes)

        if not self.simulation_mode and self._client is not None:
            try:
                payload = {
                    "amount": amount_paise,
                    "currency": currency,
                    "receipt": f"rcpt_{uuid.uuid4().hex[:8]}",
                    "notes": default_notes,
                }
                order_resp = self._client.order.create(data=payload)
                if order_resp and "id" in order_resp:
                    return str(order_resp["id"])
            except Exception as err:
                logger.error("Razorpay order creation failed via SDK: %s. Falling back to simulated order ID.", err)

        # Simulation fallback
        simulated_order_id = f"order_{uuid.uuid4().hex[:14]}"
        return simulated_order_id

    def create_payment_link(
        self,
        amount: float,
        description: str,
        customer_id: Optional[str] = None,
    ) -> str:
        amount_paise = int(amount * 100)
        ref_id = f"plink_{uuid.uuid4().hex[:10]}"

        if not self.simulation_mode and self._client is not None:
            try:
                payload = {
                    "amount": amount_paise,
                    "currency": "INR",
                    "accept_partial": False,
                    "description": description,
                    "reference_id": ref_id,
                    "customer": {
                        "name": f"Synthetic {customer_id or 'Customer'}",
                        "email": f"{customer_id or 'customer'}@example.invalid",
                    },
                    "notify": {"sms": False, "email": False},
                }
                link_resp = self._client.payment_link.create(payload)
                if link_resp and "short_url" in link_resp:
                    return str(link_resp["short_url"])
            except Exception as err:
                logger.error("Razorpay payment link creation failed via SDK: %s. Falling back to simulated link.", err)

        # Simulation fallback
        return f"https://rzp.io/i/{ref_id[:8]}"


# Singleton instance and standalone functional wrappers for convenience
razorpay_wrapper = RazorpayClientWrapper()


def create_recovery_order(
    amount: float,
    currency: str = "INR",
    notes: Optional[Dict[str, Any]] = None,
) -> str:
    return razorpay_wrapper.create_recovery_order(amount=amount, currency=currency, notes=notes)


def create_payment_link(
    amount: float,
    description: str,
    customer_id: Optional[str] = None,
) -> str:
    return razorpay_wrapper.create_payment_link(amount=amount, description=description, customer_id=customer_id)
