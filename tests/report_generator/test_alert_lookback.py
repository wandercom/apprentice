"""Report alert queries use the configured lookback from the report timestamp."""

from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest

from apprentice.report_generator import core
from apprentice.report_generator.exceptions import DataSourceError
from apprentice.report_generator.models import Alert, ReportConfig


@pytest.fixture
def generator():
    confidence = Mock()
    confidence.get_task_types.return_value = ["summary"]
    confidence.get_confidence_report.return_value = dict(
        task_type="summary", phase="shadow", confidence_score=0.8,
        trend="stable", sampling_frequency=1.0,
    )
    budget = Mock()
    budget.get_cost_breakdown.return_value = dict(
        total_remote_spend="0", estimated_local_savings="0", cost_per_task={},
        budget_limit="10", budget_remaining="10", budget_utilization_pct=0,
    )
    audit = Mock()
    audit.get_correlation_history.return_value = dict(
        task_type="summary", windows_requested=3, windows_available=0, windows=[],
    )
    return core.ReportGenerator(confidence, budget, audit)


@pytest.mark.parametrize("hours, expected", [(1, 60), (24, 1440)])
def test_alert_lookback(generator, monkeypatch, hours, expected):
    now = datetime(2026, 1, 15, 12, 0, 0, 123456, tzinfo=timezone.utc)
    clock = Mock()
    clock.now.return_value = now
    monkeypatch.setattr(core, "datetime", clock)
    alerts = [
        Alert(
            alert_id=str(i),
            alert_type="staleness",
            severity="warning",
            message="Stale summary",
            timestamp=(now - timedelta(minutes=i, seconds=30)).isoformat(),
        )
        for i in range(10_000)
    ]

    def get_alerts(since):
        return [alert for alert in alerts if datetime.fromisoformat(alert.timestamp) >= since]

    audit = generator.audit_source
    audit.get_alerts.side_effect = get_alerts
    config = ReportConfig(correlation_window_count=3, alerts_lookback_hours=hours)
    report = generator.generate_report(config)

    clock.now.assert_called_once_with(timezone.utc)
    assert report.generated_at == "2026-01-15T12:00:00.123456Z"
    audit.get_correlation_history.assert_called_once_with("summary", 3)
    audit.get_alerts.assert_called_once_with(now - timedelta(hours=hours))
    assert audit.get_alerts.call_args.args[0].utcoffset() == timedelta(0)
    assert report.alerts == alerts[:expected]


def test_alert_source_failure(generator):
    generator.audit_source.get_alerts.side_effect = OSError("audit offline")
    config = ReportConfig(correlation_window_count=3, alerts_lookback_hours=1)

    with pytest.raises(DataSourceError, match="Audit source unavailable: audit offline"):
        generator.generate_report(config)
