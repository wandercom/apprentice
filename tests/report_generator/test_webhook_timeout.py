import httpcore
import httpx
import pytest

from apprentice.report_generator.core import WebhookDelivery
from apprentice.report_generator.models import (
    CorrelationHistory,
    CostBreakdown,
    DeliveryStatus,
    SystemReport,
    TaskConfidenceReport,
    TrendDirection,
)


async def deliver(handler, *, task_count=0, timeout_seconds=2):
    tasks = [f"task-{i}" for i in range(task_count)]
    report = SystemReport(
        report_id="fc139501-d173-4921-8974-91a39eda6a5b",
        generated_at="2026-01-01T00:00:00Z",
        task_confidence_reports=[
            TaskConfidenceReport(
                task_type=task, phase="shadow", confidence_score=0.5,
                trend=TrendDirection.stable, sampling_frequency=1.0,
            )
            for task in tasks
        ],
        cost_breakdown=CostBreakdown(
            total_remote_spend="0.00",
            estimated_local_savings="0.00",
            cost_per_task=dict.fromkeys(tasks, "0.00"),
            budget_limit="10.00",
            budget_remaining="10.00",
            budget_utilization_pct=0.0,
        ),
        correlation_histories=[
            CorrelationHistory(
                task_type=task, windows_requested=1, windows_available=0, windows=[]
            )
            for task in tasks
        ],
        alerts=[],
        task_types_count=task_count,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await WebhookDelivery(client).deliver_webhook(
            report, "https://timeout.invalid/report", timeout_seconds=timeout_seconds
        )


@pytest.mark.asyncio
async def test_large_report_write_timeout_without_message():
    async def handler(request):
        raise httpcore.WriteTimeout()

    result = await deliver(handler, task_count=10_000, timeout_seconds=1)
    assert result.status == DeliveryStatus.timeout
    assert result.http_status_code == 0
    assert result.error_message == "Request timeout: Exceeded the 1s limit"


@pytest.mark.asyncio
async def test_httpcore_write_timeout_preserves_detail():
    async def handler(request):
        raise httpcore.WriteTimeout("write stalled")

    result = await deliver(handler)
    assert result.status == DeliveryStatus.timeout
    assert result.http_status_code == 0
    assert result.error_message == "Request timeout: write stalled"


@pytest.mark.asyncio
async def test_httpcore_read_timeout():
    def handler(request):
        raise httpcore.ReadTimeout("read timed out")

    result = await deliver(handler)
    assert result.status == DeliveryStatus.timeout
    assert result.http_status_code == 0
    assert result.error_message == "Request timeout: read timed out"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "message"),
    [
        (httpcore.ConnectTimeout("dial stalled"), "Request timeout: dial stalled"),
        (httpcore.PoolTimeout(), "Request timeout: Exceeded the 2s limit"),
    ],
)
async def test_httpcore_connection_and_pool_timeouts(error, message):
    def handler(request):
        raise error

    result = await deliver(handler, timeout_seconds=2)
    assert result.status == DeliveryStatus.timeout
    assert result.http_status_code == 0
    assert result.error_message == message


@pytest.mark.asyncio
async def test_httpcore_connection_error_remains_failure():
    def handler(request):
        raise httpcore.ConnectError("connection refused")

    result = await deliver(handler)
    assert result.status == DeliveryStatus.failure
    assert result.http_status_code == 0
    assert result.error_message == "connection refused"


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
@pytest.mark.parametrize("message", ["", " \t\n", "  connection reset by peer  "])
async def test_webhook_read_failure(message):
    def handler(request):
        raise httpx.ReadError(message)

    result = await deliver(handler, task_count=1)
    assert result.status == DeliveryStatus.failure
    assert result.http_status_code == 0
    if message.strip():
        assert result.error_message == message
    else:
        assert "read" in result.error_message.lower()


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
