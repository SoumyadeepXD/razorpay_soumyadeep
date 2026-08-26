from unittest.mock import patch, MagicMock
from integrations.razorpay_client import (
    create_recovery_order,
    create_payment_link,
    RazorpayClientWrapper,
)


def test_create_recovery_order_simulation():
    order_id = create_recovery_order(amount=999.0, currency="INR", notes={"test": "true"})
    assert isinstance(order_id, str)
    assert order_id.startswith("order_")


def test_create_payment_link_simulation():
    url = create_payment_link(amount=1499.0, description="Test description", customer_id="fake_cust_123")
    assert isinstance(url, str)
    assert "https://rzp.io/i/" in url


def test_razorpay_sdk_error_handling_graceful():
    # Test that SDK error does not raise uncaught exception but falls back to simulated ID
    with patch("razorpay.Client") as mock_client:
        mock_instance = MagicMock()
        mock_instance.order.create.side_effect = Exception("Razorpay API Timeout")
        mock_client.return_value = mock_instance

        client = RazorpayClientWrapper(simulation_mode=False)
        client._client = mock_instance

        # Must not crash
        order_id = client.create_recovery_order(amount=500.0)
        assert order_id.startswith("order_")
