import asyncio
import json
import re
import time
from importlib.util import find_spec
from unittest.mock import AsyncMock, Mock, patch

import anyio
import httpcore
import httpx
import pytest
from pydantic import model_serializer

from apprentice.report_generator import DeliveryStatus, SystemReport, WebhookDelivery
from tests.test_report_generator import make_system_report

REPORT_ID = "fc139501-d173-4921-8974-91a39eda6a5b"

async def deliver(handler, *, task_count=0, timeout_seconds=2):
    tasks = [f"task-{i}" for i in range(task_count)]
    confidence = dict(phase="shadow", confidence_score=0.5, trend="stable", sampling_frequency=1.0)
    history = dict(windows_requested=1, windows_available=0, windows=[])
    report = SystemReport(
        report_id=REPORT_ID, generated_at="2026-01-01T00:00:00Z", alerts=[], task_types_count=task_count,
        task_confidence_reports=[dict(task_type=task, **confidence) for task in tasks],
        correlation_histories=[dict(task_type=task, **history) for task in tasks],
        cost_breakdown=dict(
            total_remote_spend="0.00", estimated_local_savings="0.00", cost_per_task=dict.fromkeys(tasks, "0.00"),
            budget_limit="10.00", budget_remaining="10.00", budget_utilization_pct=0.0,
        ),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await WebhookDelivery(client).deliver_webhook(report, "https://timeout.invalid/report", timeout_seconds)

def assert_timeout(result, limit, detail=None):
    assert (result.status, result.http_status_code) == (DeliveryStatus.timeout, 0)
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
    assert_timeout(await deliver(handler, task_count=10_000, timeout_seconds=1), 1)

@pytest.mark.asyncio
@pytest.mark.parametrize(("error_type", "message"), [
    (httpcore.WriteTimeout, "write stalled"), (httpcore.ReadTimeout, "read timed out"),
    (httpcore.ConnectTimeout, "dial stalled"), (httpcore.PoolTimeout, "pool busy"),
])
async def test_httpcore_timeouts(error_type, message):
    mock = AsyncMock if error_type is httpcore.WriteTimeout else Mock
    assert_timeout(await deliver(mock(side_effect=error_type(message)), timeout_seconds=2), 2, message)

@pytest.mark.asyncio
@pytest.mark.parametrize(("error_type", "message", "task_count"), [
    (httpcore.ConnectError, "connection refused", 0),
    (httpcore.ConnectError, "DNS lookup failed for timeout.invalid", 0),
    (httpx.ConnectError, "DNS lookup failed for timeout.invalid", 1),
    (httpx.ConnectError, "  connection reset by peer  ", 1),
])
async def test_connection_failure_preserves_detail(error_type, message, task_count):
    result = await deliver(Mock(side_effect=error_type(message)), task_count=task_count)
    assert (result.status, result.http_status_code, result.error_message) == (DeliveryStatus.failure, 0, message)

@pytest.mark.asyncio
@pytest.mark.parametrize(("error", "task_count", "limit"), [
    (httpcore.ConnectTimeout(""), 0, 2), (httpcore.ConnectTimeout(), 0, 2), (httpcore.ConnectTimeout(), 1, 2),
    (httpcore.ConnectTimeout(), 1, 7), (httpcore.PoolTimeout(""), 0, 2), (httpcore.PoolTimeout(), 0, 2),
    (httpcore.PoolTimeout(), 1, 2), (httpcore.PoolTimeout(), 1, 7), (httpx.ReadTimeout(""), 0, 2),
])
async def test_timeout_without_message(error, task_count, limit):
    assert_timeout(await deliver(Mock(side_effect=error), task_count=task_count, timeout_seconds=limit), limit)

@pytest.mark.asyncio
@pytest.mark.parametrize("error", [
    httpx.ConnectError(""), httpx.ConnectError("\u2003\u00a0"), httpx.ConnectError(" \t\n"),
    httpcore.ConnectError(), httpcore.ConnectError(" \t\n"),
])
async def test_connect_error_without_detail(error):
    result = await deliver(Mock(side_effect=error), task_count=1)
    assert (result.status, result.http_status_code) == (DeliveryStatus.failure, 0)
    assert result.error_message and "connection" in result.error_message.lower()

@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [httpx.ReadError, httpx.RemoteProtocolError])
@pytest.mark.parametrize("message", [
    "", "   ", " \t\n", "\u200b", "\ufe0f", "\u2800", "\u3164",
    "\u115f \u1160\u200b\uffa0", "  connection reset by peer  ",
])
async def test_webhook_read_failure(error_type, message):
    for count in (0, 1):
        result = await deliver(Mock(side_effect=error_type(message)), task_count=count)
        expected = message if message == "  connection reset by peer  " else error_type.__name__
        assert (result.status, result.http_status_code, result.error_message) == (DeliveryStatus.failure, 0, expected)

@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [None, asyncio.eager_task_factory], ids=["default", "eager"])
async def test_cancel_before_dispatch_sends_only_on_manual_retry(factory):
    report_ids = []

    def handler(request):
        report_ids.append(json.loads(request.content)["report_id"])
        return httpx.Response(204)

    loop = asyncio.get_running_loop()
    previous = loop.get_task_factory()
    loop.set_task_factory(factory)
    try:
        job = asyncio.create_task(deliver(handler, task_count=1, timeout_seconds=5))
        loop.call_soon(job.cancel, "withdrawn")
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await job
        assert cancelled.value.args == ("withdrawn",)
        assert report_ids == []
        retry = await deliver(handler, task_count=1, timeout_seconds=5)
        assert (retry.status, retry.http_status_code) == (DeliveryStatus.success, 204)
        assert report_ids == [REPORT_ID]
    finally:
        loop.set_task_factory(previous)

def slow_submission(loop, coro, **kwargs):
    task = asyncio.Task(coro, loop=loop, **kwargs)
    # Simulate a scheduling stall after enqueueing, before the loop can run the task.
    time.sleep(1.1)
    return task


@pytest.mark.parametrize(
    ("factory", "timeout"),
    [(None, 5), (asyncio.eager_task_factory, 5), (slow_submission, 1)],
    ids=["default", "eager", "deadline-during-submission"],
)
def test_withdrawal_during_serialization_prevents_dispatch(factory, timeout):
    async def check():
        withdrawals = []
        delivered = []

        class WithdrawOnce(SystemReport):
            @model_serializer(mode="wrap")
            def serialize(self, serialize_report):
                data = serialize_report(self)
                # Cancel while delivery is running, before it can start a POST.
                if not withdrawals:
                    withdrawals.append((job.cancel("withdrawn"), post.call_count))
                return data

        def handler(request):
            delivered.append(json.loads(request.content)["report_id"])
            return httpx.Response(204)

        report = WithdrawOnce.model_validate(make_system_report().model_dump())
        url = "https://cancel.invalid/report"
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False) as client:
            delivery = WebhookDelivery(client)
            with patch.object(client, "post", wraps=client.post) as post:
                loop = asyncio.get_running_loop()
                previous = loop.get_task_factory()
                loop.set_task_factory(factory)
                try:
                    # Queue the delivery even on loops that start child tasks eagerly.
                    job = asyncio.Task(delivery.deliver_webhook(report, url, timeout), eager_start=False)
                    result = await job
                except asyncio.CancelledError as error:
                    reason = error.args
                else:
                    pytest.fail(f"Withdrawal {withdrawals} returned {result.status} instead of raising CancelledError")
                finally:
                    loop.set_task_factory(previous)

                assert withdrawals == [(True, 0)]
                assert reason == ("withdrawn",)
                before_retry = post.call_count
                retry = await delivery.deliver_webhook(report, url, 5)
                assert (retry.status, retry.http_status_code) == (DeliveryStatus.success, 204)
                assert (before_retry, post.call_count, delivered) == (0, 1, [report.report_id])

    asyncio.run(check())


def test_withdrawal_is_local_to_one_delivery_on_a_shared_client():
    async def check():
        first, second = make_system_report(), make_system_report()
        url = "https://cancel.invalid/report"
        transport = httpx.MockTransport(lambda request: httpx.Response(204))
        async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
            with patch.object(client, "post", wraps=client.post) as post:
                delivery = WebhookDelivery(client)
                job = asyncio.create_task(delivery.deliver_webhook(first, url, 5))
                other = asyncio.create_task(delivery.deliver_webhook(second, url, 5))
                asyncio.get_running_loop().call_soon(job.cancel, "withdrawn")
                with pytest.raises(asyncio.CancelledError) as cancelled:
                    await job

                assert cancelled.value.args == ("withdrawn",)
                result = await other
                assert (result.status, result.http_status_code) == (DeliveryStatus.success, 204)
                post.assert_called_once_with(url, json=second.model_dump(), timeout=5)

    asyncio.run(check())

async def assert_late_timeout(scenario):
    async def handler(request):
        try:
            if scenario != "queued":
                await asyncio.sleep(1.25)
        except asyncio.CancelledError as exc:
            if scenario == "read_error":
                raise httpx.ReadError("read interrupted", request=request) from exc
            if scenario != "suppress":
                raise
        return httpx.Response(204)

    post = AsyncMock(side_effect=handler)
    if scenario == "queued":
        asyncio.get_running_loop().call_soon(time.sleep, 1.1)
    assert_timeout(await deliver(post, task_count=1, timeout_seconds=1), 1)
    assert post.call_count == post.await_count == (0 if scenario == "queued" else 1)

@pytest.mark.asyncio
@pytest.mark.parametrize("queued_delay", [False, True])
async def test_late_no_content_times_out_without_retry(queued_delay):
    await assert_late_timeout("queued" if queued_delay else "post")

@pytest.mark.asyncio
async def test_read_error_during_deadline_cancellation_is_timeout():
    await assert_late_timeout("read_error")

@pytest.mark.asyncio
async def test_no_content_after_suppressed_cancellation_is_timeout():
    await assert_late_timeout("suppress")

@pytest.mark.asyncio
@pytest.mark.parametrize(("task_count", "timeout_seconds", "block_after"), [(0, 2, False), (1, 1, False), (1, 1, True)])
async def test_no_content_is_success(task_count, timeout_seconds, block_after):
    async def queue_delay(request):
        asyncio.get_running_loop().call_soon(time.sleep, 1.1)
        return httpx.Response(204)

    handler = queue_delay if block_after else (lambda request: httpx.Response(204))
    result = await deliver(handler, task_count=task_count, timeout_seconds=timeout_seconds)
    assert (result.status, result.http_status_code) == (DeliveryStatus.success, 204)
    assert result.error_message is None

@pytest.mark.asyncio
@pytest.mark.parametrize("read_error", [False, True])
async def test_post_finishes_before_overdue_timer_runs(read_error):
    async def handler(request):
        time.sleep(1.05)  # Block the timer callback during the POST.
        if read_error:
            raise httpx.ReadError("late read", request=request)
        return httpx.Response(204)

    assert_timeout(await deliver(handler, task_count=1, timeout_seconds=1), 1)

@pytest.mark.asyncio
async def test_deadline_does_not_wait_for_transport_cleanup():
    release, cancelled, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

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

@pytest.mark.parametrize("backend", ["asyncio"] + (["trio"] if find_spec("trio") else []))
def test_delivery_on_httpx_backends(backend):
    async def check():
        async def handler(request):
            if post.await_count == 2:
                await anyio.sleep(1.25)
            return httpx.Response(204)

        post = AsyncMock(side_effect=handler)
        immediate = await deliver(post, task_count=1, timeout_seconds=1)
        assert (immediate.status, immediate.http_status_code) == (DeliveryStatus.success, 204)
        assert_timeout(await deliver(post, task_count=1, timeout_seconds=1), 1)
        assert post.call_count == post.await_count == 2
    anyio.run(check, backend=backend)
