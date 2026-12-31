"""Core classes for report generation, formatting, and webhook delivery."""
import asyncio
import json
import time
import unicodedata
import uuid
from contextvars import copy_context
from datetime import datetime, timedelta, timezone
from typing import Any

import anyio
import httpcore
import httpx

from .models import SystemReport, ReportConfig, FormattedReport, ReportFormat, DeliveryResult, DeliveryStatus
from .exceptions import DataSourceError, EmptyReportError, FormattingError


class ReportGenerator:
    """Generates SystemReports by aggregating data from injected data sources."""

    def __init__(self, confidence_source: Any, budget_source: Any, audit_source: Any):
        self.confidence_source = confidence_source
        self.budget_source = budget_source
        self.audit_source = audit_source

    def generate_report(self, config: ReportConfig) -> SystemReport:
        """Generate a complete SystemReport from all data sources."""
        report_id = str(uuid.uuid4())
        generated_at = datetime.now(timezone.utc)

        # Fetch task types from confidence source
        try:
            task_types = self.confidence_source.get_task_types()
        except Exception as e:
            raise DataSourceError(f"Confidence source unavailable: {e}")

        if not task_types:
            raise EmptyReportError("No task types found in system")

        # Fetch task confidence reports
        task_confidence_reports = []
        try:
            for task_type in task_types:
                report = self.confidence_source.get_confidence_report(task_type)
                task_confidence_reports.append(report)
        except Exception as e:
            raise DataSourceError(f"Confidence source unavailable: {e}")

        # Fetch cost breakdown
        try:
            cost_breakdown = self.budget_source.get_cost_breakdown()
        except Exception as e:
            raise DataSourceError(f"Budget source unavailable: {e}")

        # Fetch correlation histories
        correlation_histories = []
        try:
            for task_type in task_types:
                history = self.audit_source.get_correlation_history(
                    task_type, config.correlation_window_count
                )
                correlation_histories.append(history)
        except Exception as e:
            raise DataSourceError(f"Audit source unavailable: {e}")

        # Fetch alerts
        try:
            since = generated_at - timedelta(hours=config.alerts_lookback_hours)
            alerts = self.audit_source.get_alerts(since)
        except Exception as e:
            raise DataSourceError(f"Audit source unavailable: {e}")

        return SystemReport(
            report_id=report_id,
            generated_at=generated_at.isoformat().replace('+00:00', 'Z'),
            task_confidence_reports=task_confidence_reports,
            cost_breakdown=cost_breakdown,
            correlation_histories=correlation_histories,
            alerts=alerts,
            task_types_count=len(task_confidence_reports),
        )


class ReportFormatter:
    """Formats SystemReports into various output formats."""

    def format_report(self, report: SystemReport, output_format: str) -> FormattedReport:
        """Format a SystemReport into the requested output format."""
        try:
            if output_format == "json" or output_format == ReportFormat.json:
                content = self._format_json(report)
            elif output_format == "cli_summary" or output_format == ReportFormat.cli_summary:
                content = self._format_cli_summary(report)
            else:
                raise FormattingError(f"Unknown format: {output_format}")

            return FormattedReport(
                content=content,
                format=ReportFormat(output_format),
                report_id=report.report_id,
                content_length=len(content),
            )
        except (ValueError, TypeError, AttributeError) as e:
            raise FormattingError(f"Serialization error: {e}")

    def _format_json(self, report: SystemReport) -> str:
        """Format report as JSON."""
        data = report.model_dump()
        return json.dumps(data, indent=2)

    def _format_cli_summary(self, report: SystemReport) -> str:
        """Format report as human-readable CLI summary."""
        lines = []
        lines.append("=" * 80)
        lines.append(f"SYSTEM REPORT - {report.report_id}")
        lines.append(f"Generated: {report.generated_at}")
        lines.append("=" * 80)
        lines.append("")

        # Task Confidence Section
        lines.append("TASK CONFIDENCE REPORTS")
        lines.append("-" * 80)
        for tcr in report.task_confidence_reports:
            lines.append(f"  Task: {tcr.task_type}")
            lines.append(f"    Phase: {tcr.phase}")
            lines.append(f"    Confidence: {tcr.confidence_score:.2f}")
            lines.append(f"    Trend: {tcr.trend.value}")
            lines.append(f"    Sampling Frequency: {tcr.sampling_frequency:.2f}")
            lines.append("")

        # Cost Breakdown Section
        lines.append("COST BREAKDOWN")
        lines.append("-" * 80)
        cb = report.cost_breakdown
        lines.append(f"  Total Remote Spend: ${cb.total_remote_spend}")
        lines.append(f"  Estimated Local Savings: ${cb.estimated_local_savings}")
        lines.append(f"  Budget Limit: ${cb.budget_limit}")
        lines.append(f"  Budget Remaining: ${cb.budget_remaining}")
        lines.append(f"  Budget Utilization: {cb.budget_utilization_pct:.2f}%")
        lines.append("")

        # Correlation Histories Section
        lines.append("CORRELATION HISTORIES")
        lines.append("-" * 80)
        for ch in report.correlation_histories:
            lines.append(f"  Task: {ch.task_type}")
            lines.append(f"    Windows Requested: {ch.windows_requested}")
            lines.append(f"    Windows Available: {ch.windows_available}")
            lines.append("")

        # Alerts Section
        lines.append("ALERTS")
        lines.append("-" * 80)
        if report.alerts:
            for alert in report.alerts:
                lines.append(f"  [{alert.severity.value.upper()}] {alert.alert_type.value}")
                lines.append(f"    Message: {alert.message}")
                if alert.task_type:
                    lines.append(f"    Task Type: {alert.task_type}")
                lines.append(f"    Timestamp: {alert.timestamp}")
                lines.append("")
        else:
            lines.append("  No alerts")
            lines.append("")

        lines.append("=" * 80)

        return "\n".join(lines)


class WebhookDelivery:
    """Handles webhook delivery of reports via HTTP POST."""

    def __init__(self, client: Any):
        self.client = client
        self._pending = set()

    async def _post(self, url, data, timeout, deadline):
        async def post(waiter=None, dispatch=None):
            if dispatch is not None:
                # Eager tasks must wait until the caller can pass cancellation on to the future.
                await dispatch.wait()
            if anyio.current_time() >= deadline:
                raise TimeoutError
            if waiter is not None and waiter.cancelled():
                raise asyncio.CancelledError
            # Check completion here, before unrelated callbacks can delay the waiter.
            try:
                response = await self.client.post(url, json=data, timeout=timeout)
            except Exception as exc:
                if anyio.current_time() >= deadline:
                    raise TimeoutError from exc
                raise
            if anyio.current_time() >= deadline:
                raise TimeoutError
            return response

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            waiter = loop.create_future()
            dispatch = asyncio.Event()
            task = loop.create_task(post(waiter, dispatch))
            self._pending.add(task)  # Retain the POST if the transport suppresses cancellation.
            loop.call_soon(dispatch.set)

            def wake(done=None):
                if done is not None:
                    self._pending.discard(done)
                    if not done.cancelled():
                        done.exception()  # Observe errors even after the caller leaves.
                if not waiter.done():
                    waiter.set_result(None)

            task.add_done_callback(wake)
            # Wake the caller on timeout without replacing a pending CancelledError.
            timer = loop.call_at(deadline, wake)
            try:
                await waiter
                if not task.done():
                    raise TimeoutError
                return task.result()
            finally:
                timer.cancel()
                if not task.done():
                    task.cancel()

        import trio

        ready = trio.Event()
        scope = trio.CancelScope()
        response = error = None

        async def run_post():
            nonlocal response, error
            try:
                with scope:
                    await trio.lowlevel.checkpoint_if_cancelled()
                    response = await post()
            except Exception as exc:
                error = exc
            finally:
                ready.set()

        trio.lowlevel.spawn_system_task(run_post, context=copy_context())
        try:
            with trio.move_on_at(deadline) as wait:
                await ready.wait()
            if wait.cancelled_caught and not ready.is_set():
                raise TimeoutError
            if error is not None:
                raise error
            return response
        finally:
            scope.cancel()

    async def deliver_webhook(self, report: SystemReport, webhook_url: str, timeout_seconds: int) -> DeliveryResult:
        """Deliver a SystemReport via HTTP POST to webhook URL."""
        start_ns = time.monotonic_ns()
        attempt_timestamp = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')

        def result(status, code=0, message=None):
            return DeliveryResult(
                status=status,
                http_status_code=code,
                url=webhook_url,
                attempt_timestamp=attempt_timestamp,
                error_message=message,
                duration_ms=(time.monotonic_ns() - start_ns) // 1_000_000,
            )

        try:
            try:
                json_data = report.model_dump()
            except Exception as exc:
                return result(DeliveryStatus.failure, message=f"Serialization failure: {exc}")
            deadline = anyio.current_time() + timeout_seconds
            try:
                response = await self._post(webhook_url, json_data, timeout_seconds, deadline)
                code = response.status_code
                if 200 <= code <= 299:
                    return result(DeliveryStatus.success, code)
                return result(DeliveryStatus.failure, code, f"Webhook returned non-2xx status code: {code}")
            except Exception as exc:
                if isinstance(exc, (httpx.TimeoutException, httpcore.TimeoutException, TimeoutError)):
                    detail = str(exc).strip() or f"Exceeded the {timeout_seconds}s limit"
                    return result(DeliveryStatus.timeout, message=f"Request timeout: {detail}")
                detail = str(exc)
                text = (c for c in detail if c not in "\u115f\u1160\u2800\u3164\uffa0")
                if not any(unicodedata.category(c)[0] in "LNPS" for c in text):
                    connection = isinstance(exc, (httpx.ConnectError, httpcore.ConnectError))
                    detail = "Webhook connection failed" if connection else type(exc).__name__
                return result(DeliveryStatus.failure, message=detail)
        except Exception as exc:
            return result(DeliveryStatus.failure, message=f"Unexpected error: {exc}")
