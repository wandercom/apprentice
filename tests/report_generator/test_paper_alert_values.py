"""Check report alerts against the literal values supplied by an audit source."""

import json
from itertools import product
from random import Random

import pytest
from pydantic import ValidationError

from apprentice.report_generator.models import Alert, AlertSeverity, AlertType


def paper_fields(sheet, alert_type="quality_degradation", severity="warning"):
    return {
        "alert_id": f"00000000-0000-4000-8000-{sheet:012d}",
        "alert_type": alert_type,
        "severity": severity,
        "message": f'  Sheet {sheet:02d} — "ink"\nFold ↗  ',
        "timestamp": f"2032-04-16T10:00:{sheet - 1:02d}Z",
    }


def check_round_trip(alert, expected):
    raw = alert.model_dump_json()
    restored = Alert.model_validate_json(raw)
    for instance in (alert, restored):
        assert instance.task_type == expected["task_type"]
        assert instance.alert_type is AlertType[expected["alert_type"]]
        assert instance.severity is AlertSeverity[expected["severity"]]
        assert instance.model_dump() == expected
    assert json.loads(raw) == expected


@pytest.mark.parametrize("task", [{}, {"task_type": ""}], ids=["omitted", "empty"])
def test_system_wide_alert(task):
    fields = paper_fields(2)
    check_round_trip(Alert(**fields, **task), {**fields, "task_type": ""})


@pytest.mark.parametrize("seed", range(1, 11))
def test_paper_alert_round_trips(seed):
    alert_types = (
        "quality_degradation", "budget_warning", "budget_exhausted",
        "staleness", "local_model_failure", "fine_tuning_failure",
    )
    pairs = list(product(alert_types, ("info", "warning", "critical")))
    Random(seed).shuffle(pairs)
    history = []
    for action in range(50):
        # Exercise each pair with both an omitted task and a named task.
        alert_type, severity = pairs[(action // 2) % len(pairs)]
        fields = paper_fields(action + 1, alert_type, severity)
        if action % 2:
            fields["task_type"] = f"Fold-{seed}-{action}"
        expected = {"task_type": "", **fields}
        check_round_trip(Alert(**fields), expected)
        history.append((json.dumps(fields), expected))

    # Replay the original JSON inputs, including omissions, in reverse order.
    for raw, expected in reversed(history):
        check_round_trip(Alert.model_validate_json(raw), expected)


def test_alert_fields_are_frozen():
    fields = paper_fields(2)
    alert = Alert(**fields)
    changes = {**paper_fields(3, "staleness", "info"), "task_type": "fold"}
    for name, value in changes.items():
        with pytest.raises(ValidationError) as error:
            setattr(alert, name, value)
        assert error.value.errors()[0]["type"] == "frozen_instance"
    assert alert.model_dump() == {**fields, "task_type": ""}


def test_misspelled_severity_is_rejected():
    fields = paper_fields(2, severity="warnng")
    with pytest.raises(ValidationError, match="severity"):
        Alert(**fields)
    with pytest.raises(ValidationError, match="severity"):
        Alert.model_validate_json(json.dumps(fields))
