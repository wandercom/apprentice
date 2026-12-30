"""Webhook elapsed time stays independent of wall-clock corrections."""

from datetime import datetime, timedelta
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from apprentice.report_generator import core
from apprentice.report_generator.models import DeliveryStatus


@pytest.mark.parametrize(
    "wall_after, response_code, expected_status, error",
    [
        (999.125, 200, DeliveryStatus.success, None),
        (1001.125, 200, DeliveryStatus.success, None),
        (999.125, 503, DeliveryStatus.failure, None),
        (999.125, None, DeliveryStatus.timeout, TimeoutError("Request timed out")),
        (999.125, None, DeliveryStatus.timeout, TimeoutError()),
        (999.125, None, DeliveryStatus.timeout, httpx.ReadTimeout("")),
    ],
)
async def test_delivery_during_clock_correction(
    monkeypatch, wall_after, response_code, expected_status, error
):
    clock = Mock()
    clock.time.return_value = 1000.000
    clock.monotonic_ns.return_value = 0
    monkeypatch.setattr(core, "time", clock)

    async def post(url, *, json, timeout):
        clock.time.return_value = wall_after
        clock.monotonic_ns.return_value = 125_000_000
        if error is not None:
            raise error
        return Mock(status_code=response_code)

    client = Mock(post=AsyncMock(side_effect=post))
    report = Mock()
    report.model_dump.return_value = {"report_id": "test-report"}
    url = "https://example.invalid/webhook"

    result = await core.WebhookDelivery(client).deliver_webhook(report, url, 5)

    client.post.assert_awaited_once_with(url, json=report.model_dump.return_value, timeout=5)
    assert result.status == expected_status
    if expected_status == DeliveryStatus.timeout:
        assert "timeout" in result.error_message.lower()
    assert result.http_status_code == (response_code or 0)
    assert result.duration_ms == 125
    assert datetime.fromisoformat(result.attempt_timestamp).utcoffset() == timedelta(0)
