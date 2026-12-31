import asyncio
import json
import re
import time
from importlib.util import find_spec
from unittest.mock import AsyncMock

import httpcore
import httpx
import pytest

from apprentice.report_generator.core import WebhookDelivery
from apprentice.report_generator.models import (
    CorrelationHistory, CostBreakdown, DeliveryStatus, SystemReport, TaskConfidenceReport, TrendDirection,
)

REPORT_ID = "fc139501-d173-4921-8974-91a39eda6a5b"


async def deliver(handler, *, task_count=0, timeout_seconds=2):
    tasks = [f"task-{i}" for i in range(task_count)]
    report = SystemReport(
        report_id=REPORT_ID,
        generated_at="2026-01-01T00:00:00Z",
        task_confidence_reports=[
            TaskConfidenceReport(
                task_type=task, phase="shadow", confidence_score=0.5,
                trend=TrendDirection.stable, sampling_frequency=1.0,
            )
            for task in tasks
        ],
        cost_breakdown=CostBreakdown(
            total_remote_spend="0.00", estimated_local_savings="0.00",
            cost_per_task=dict.fromkeys(tasks, "0.00"),
            budget_limit="10.00", budget_remaining="10.00", budget_utilization_pct=0.0,
        ),
        correlation_histories=[
            CorrelationHistory(task_type=task, windows_requested=1, windows_available=0, windows=[])
            for task in tasks
        ],
        alerts=[],
        task_types_count=task_count,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await WebhookDelivery(client).deliver_webhook(
            report, "https://timeout.invalid/report", timeout_seconds=timeout_seconds
        )


def raising(error):
    def handler(request):
        raise error

    return handler


def assert_timeout(result, limit, detail=None):
    assert result.status == DeliveryStatus.timeout
    assert result.http_status_code == 0
    message = result.error_message
    assert message and re.search(r"\btime(?:out|d out)\b", message, re.I)
    if detail:
        assert detail in message
    else:
        duration = re.search(r"(?<![\d.+-])([+-]?\d+)\s*s(?:ec(?:ond)?s?)?\b", message, re.I)
        assert duration and int(duration.group(1)) == limit


@pytest.mark.asyncio
async def test_large_report_write_timeout_without_message():
    handler = AsyncMock(side_effect=httpcore.WriteTimeout())
    result = await deliver(handler, task_count=10_000, timeout_seconds=1)
    assert_timeout(result, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(("error_type", "message"), [
    (httpcore.WriteTimeout, "write stalled"),
    (httpcore.ReadTimeout, "read timed out"),
    (httpcore.ConnectTimeout, "dial stalled"),
    (httpcore.PoolTimeout, "pool busy"),
])
async def test_httpcore_timeouts(error_type, message):
    error = error_type(message)
    handler = AsyncMock(side_effect=error) if error_type is httpcore.WriteTimeout else raising(error)
    result = await deliver(handler, timeout_seconds=2)
    assert_timeout(result, 2, message)


@pytest.mark.asyncio
@pytest.mark.parametrize(("error_type", "message", "task_count"), [
    (httpcore.ConnectError, "connection refused", 0),
    (httpcore.ConnectError, "DNS lookup failed for timeout.invalid", 0),
    (httpx.ConnectError, "DNS lookup failed for timeout.invalid", 1),
    (httpx.ConnectError, "  connection reset by peer  ", 1),
])
async def test_connection_failure_preserves_detail(error_type, message, task_count):
    result = await deliver(raising(error_type(message)), task_count=task_count)
    assert result.status == DeliveryStatus.failure
    assert result.http_status_code == 0
    assert result.error_message == message


@pytest.mark.asyncio
@pytest.mark.parametrize(("error", "task_count", "limit"), [
    (httpcore.ConnectTimeout(""), 0, 2), (httpcore.ConnectTimeout(), 0, 2),
    (httpcore.ConnectTimeout(), 1, 2), (httpcore.ConnectTimeout(), 1, 7),
    (httpcore.PoolTimeout(""), 0, 2), (httpcore.PoolTimeout(), 0, 2),
    (httpcore.PoolTimeout(), 1, 2), (httpcore.PoolTimeout(), 1, 7),
    (httpx.ReadTimeout(""), 0, 2),
])
async def test_timeout_without_message(error, task_count, limit):
    assert_timeout(await deliver(raising(error), task_count=task_count, timeout_seconds=limit), limit)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [
    httpx.ConnectError(""),
    httpx.ConnectError("\u2003\u00a0"),
    httpx.ConnectError(" \t\n"),
    httpcore.ConnectError(),
    httpcore.ConnectError(" \t\n"),
])
async def test_connect_error_without_detail(error):
    result = await deliver(raising(error), task_count=1)
    assert result.status == DeliveryStatus.failure
    assert result.http_status_code == 0
    assert result.error_message
    assert "connection" in result.error_message.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [httpx.ReadError, httpx.RemoteProtocolError])
@pytest.mark.parametrize("message", [
    "", "   ", " \t\n", "\u200b", "\ufe0f", "\u2800", "\u3164",
    "\u115f \u1160\u200b\uffa0", "  connection reset by peer  ",
])
async def test_webhook_read_failure(error_type, message):
    for count in (0, 1):
        result = await deliver(raising(error_type(message)), task_count=count)
        assert result.status == DeliveryStatus.failure
        assert result.http_status_code == 0
        expected = message if message == "  connection reset by peer  " else error_type.__name__
        assert result.error_message == expected


@pytest.mark.asyncio
async def test_cancel_before_dispatch_sends_only_on_manual_retry():
    report_ids = []

    def handler(request):
        report_ids.append(json.loads(request.content)["report_id"])
        return httpx.Response(204)

    job = asyncio.create_task(deliver(handler, task_count=1, timeout_seconds=5))
    asyncio.get_running_loop().call_soon(job.cancel, "withdrawn")
    with pytest.raises(asyncio.CancelledError) as cancelled:
        await job
    assert cancelled.value.args == ("withdrawn",)
    assert report_ids == []

    retry = await deliver(handler, task_count=1, timeout_seconds=5)
    assert retry.status == DeliveryStatus.success
    assert retry.http_status_code == 204
    assert report_ids == [REPORT_ID]


@pytest.mark.asyncio
@pytest.mark.parametrize("queued_delay", [False, True])
async def test_late_no_content_times_out_without_retry(queued_delay):
    attempts = 0

    async def handler(request):
        nonlocal attempts
        attempts += 1
        if not queued_delay:
            await asyncio.sleep(1.25)
        return httpx.Response(204)

    if queued_delay:
        asyncio.get_running_loop().call_soon(time.sleep, 1.1)
    result = await deliver(handler, task_count=1, timeout_seconds=1)
    assert_timeout(result, 1)
    assert attempts == (0 if queued_delay else 1)


@pytest.mark.asyncio
async def test_read_error_during_deadline_cancellation_is_timeout():
    attempts = 0

    async def handler(request):
        nonlocal attempts
        attempts += 1
        try:
            await asyncio.sleep(1.25)
        except asyncio.CancelledError as exc:
            raise httpx.ReadError("read interrupted", request=request) from exc
        return httpx.Response(204)

    result = await deliver(handler, task_count=1, timeout_seconds=1)
    assert_timeout(result, 1)
    assert attempts == 1


@pytest.mark.asyncio
async def test_no_content_after_suppressed_cancellation_is_timeout():
    async def handler(request):
        try:
            await asyncio.sleep(1.25)
        except asyncio.CancelledError:
            return httpx.Response(204)
        return httpx.Response(204)

    result = await deliver(handler, task_count=1, timeout_seconds=1)
    assert_timeout(result, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task_count", "timeout_seconds", "block_after"), [(0, 2, False), (1, 1, False), (1, 1, True)]
)
async def test_no_content_is_success(task_count, timeout_seconds, block_after):
    async def queue_delay(request):
        asyncio.get_running_loop().call_soon(time.sleep, 1.1)
        return httpx.Response(204)

    handler = queue_delay if block_after else (lambda request: httpx.Response(204))
    result = await deliver(handler, task_count=task_count, timeout_seconds=timeout_seconds)
    assert result.status == DeliveryStatus.success
    assert result.http_status_code == 204
    assert result.error_message is None


@pytest.mark.asyncio
@pytest.mark.parametrize("read_error", [False, True])
async def test_post_finishes_before_overdue_timer_runs(read_error):
    async def handler(request):
        # Deliberately prevent the timer callback from running during the POST.
        time.sleep(1.05)
        if read_error:
            raise httpx.ReadError("late read", request=request)
        return httpx.Response(204)

    result = await deliver(handler, task_count=1, timeout_seconds=1)
    assert_timeout(result, 1)


@pytest.mark.asyncio
async def test_deadline_does_not_wait_for_transport_cleanup():
    release = asyncio.Event()
    cancelled = asyncio.Event()
    finished = asyncio.Event()

    async def handler(request):
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            await release.wait()
        finally:
            finished.set()
        raise httpx.ReadError("late cleanup error", request=request)

    delivery = asyncio.create_task(deliver(handler, task_count=1, timeout_seconds=1))
    try:
        async with asyncio.timeout(3):
            await cancelled.wait()
            result = await asyncio.shield(delivery)
        assert not finished.is_set()
        assert_timeout(result, 1)
    finally:
        release.set()
        await delivery
        await asyncio.wait_for(finished.wait(), timeout=1)


# Exercise every installed HTTPX async backend without requiring optional Trio.
@pytest.mark.parametrize("backend", ["asyncio"] + (["trio"] if find_spec("trio") else []))
def test_delivery_on_httpx_backends(backend):
    import anyio

    async def check():
        attempts = 0

        async def handler(request):
            nonlocal attempts
            attempts += 1
            if attempts == 2:
                await anyio.sleep(1.25)
            return httpx.Response(204)

        immediate = await deliver(handler, task_count=1, timeout_seconds=1)
        assert immediate.status == DeliveryStatus.success
        assert immediate.http_status_code == 204
        late = await deliver(handler, task_count=1, timeout_seconds=1)
        assert_timeout(late, 1)
        assert attempts == 2

    anyio.run(check, backend=backend)
