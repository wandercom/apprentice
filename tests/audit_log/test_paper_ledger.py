"""In-memory regression tests for deterministic AuditEntry JSONL rows."""

import json
import random

import pytest

from src.audit_log import AuditEntry


def compact_sorted(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"))


def test_reversed_details_produce_identical_json():
    fields = {
        "timestamp": "2024-02-29T00:00:00+00:00",
        "task_name": "story",
        "event_type": "phase_transition",
    }
    details = {"b": 0, "a": 0}
    first = AuditEntry(**fields, details=details).to_json_line()
    second = AuditEntry(**fields, details={"a": 0, "b": 0}).to_json_line()

    assert first == second
    assert first == compact_sorted({**fields, "details": {"a": 0, "b": 0}})


@pytest.mark.parametrize("seed", range(10))
def test_sorted_json_lines_preserve_entry_order(seed):
    rng = random.Random(seed)
    rows = []
    expected = []
    actions = rng.choices(("flat", "nested", "array"), weights=(4, 3, 2), k=50)

    for index, action in enumerate(actions):
        values = {"z": rng.randint(-100, 100), "a": "first\r\nsecond"}
        if action == "flat":
            details = values
        elif action == "nested":
            details = {"outer": values, "active": False}
        else:
            details = {"items": [None, values, True]}

        fields = {
            "timestamp": "2024-02-29T00:00:00+00:00",
            "task_name": f"story-{index}",
            "event_type": "phase_transition",
            "details": details,
        }
        expected.append(compact_sorted(fields))
        entry = AuditEntry(**fields)
        row = entry.to_json_line()
        assert row == entry.to_json_line()
        assert "\n" not in row and "\r" not in row
        assert json.loads(row) == fields
        rows.append(row)

    joined = "\n".join(rows)
    assert [json.loads(line) for line in joined.split("\n")] == [json.loads(line) for line in expected]
    assert rows == expected
