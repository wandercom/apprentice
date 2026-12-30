import httpcore
import httpx
import pytest

from apprentice.report_generator.core import WebhookDelivery
from apprentice.report_generator.models import CostBreakdown, DeliveryStatus, SystemReport


async def deliver(handler):
    report = SystemReport(
        report_id="fc139501-d173-4921-8974-91a39eda6a5b",
        generated_at="2026-01-01T00:00:00Z",
        task_confidence_reports=[],
        cost_breakdown=CostBreakdown(
            total_remote_spend="0.00",
            estimated_local_savings="0.00",
            cost_per_task={},
            budget_limit="10.00",
            budget_remaining="10.00",
            budget_utilization_pct=0.0,
        ),
        correlation_histories=[],
        alerts=[],
        task_types_count=0,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await WebhookDelivery(client).deliver_webhook(
            report, "https://timeout.invalid/report", timeout_seconds=2
        )


@pytest.mark.asyncio
async def test_httpcore_read_timeout():
    def handler(request):
        raise httpcore.ReadTimeout("read timed out")

    result = await deliver(handler)
    assert result.status == DeliveryStatus.timeout
    assert result.http_status_code == 0
    assert result.error_message == "Request timeout: read timed out"


@pytest.mark.asyncio
async def test_read_timeout_without_message():
    def handler(request):
        raise httpx.ReadTimeout("")

    result = await deliver(handler)
    assert result.status == DeliveryStatus.timeout
    assert result.http_status_code == 0
    assert result.error_message
    assert "timeout" in result.error_message.lower()
    assert "2s" in result.error_message


@pytest.mark.asyncio
async def test_dns_failure_with_timeout_in_hostname():
    message = "DNS lookup failed for timeout.invalid"

    def handler(request):
        raise httpx.ConnectError(message)

    result = await deliver(handler)
    assert result.status == DeliveryStatus.failure
    assert result.http_status_code == 0
    assert result.error_message == message


@pytest.mark.asyncio
async def test_no_content_is_success():
    result = await deliver(lambda request: httpx.Response(204))
    assert result.status == DeliveryStatus.success
    assert result.http_status_code == 204
    assert result.error_message is None
