"""Regression coverage for independent batch destinations (PACT:04bd77:audit_log)."""

import json
import logging
import random
from copy import deepcopy

import pytest

from src.audit_log import AuditConfig, AuditEntry, EventType, JsonLinesAuditLogger


@pytest.fixture(autouse=True)
def restore_audit_logger():
    shared = logging.getLogger("apprentice.audit")
    handlers = shared.handlers[:]
    level, propagate = shared.level, shared.propagate
    try:
        yield
    finally:
        for handler in shared.handlers:
            if handler not in handlers:
                handler.close()
        shared.handlers[:] = handlers
        shared.setLevel(level)
        shared.propagate = propagate


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def classification(step, path_id, label):
    return {
        "timestamp": f"2025-01-01T00:00:{step:02d}+00:00",
        "task_name": "footpath_classification",
        "event_type": "request_routed",
        "details": {"path_id": path_id, "label": label},
    }


def test_opening_b_preserves_a_destination(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first = JsonLinesAuditLogger(AuditConfig(log_path=str(a)))
    second = JsonLinesAuditLogger(AuditConfig(log_path=str(b)))
    expected = classification(0, "trail-0", "paved")

    first.log(AuditEntry(**deepcopy(expected)))

    assert (read_rows(a), read_rows(b)) == ([expected], [])
    assert second.entries_by_task("footpath_classification") == []


@pytest.mark.parametrize("seed", range(10))
def test_batch_file_orders(tmp_path, seed):
    rng = random.Random(seed)
    ledger = {}
    batches = {}
    failures = []

    for step in range(50):
        action = rng.choices(["open", "classify", "tie", "correct"], weights=[1, 5, 2, 2])[0]
        if not batches or action == "open":
            path = tmp_path / f"batch-{step}.jsonl"
            batches[path] = JsonLinesAuditLogger(AuditConfig(log_path=str(path)))
            ledger[path] = []
        else:
            path = rng.choice(list(batches))
            history = ledger[path]
            row = classification(step, f"trail-{step}", rng.choice(["paved", "gravel"]))
            if history and action == "tie":
                row["timestamp"] = history[-1]["timestamp"]
            elif history and action == "correct":
                previous = history[-1]["details"]
                row["details"] = {
                    "path_id": previous["path_id"],
                    "label": "gravel" if previous["label"] == "paved" else "paved",
                    "correction": True,
                }
            batches[path].log(AuditEntry(**deepcopy(row)))
            history.append(row)

        # Finish all 50 actions even when an earlier write went to the wrong file.
        for destination, logger in batches.items():
            expected = ledger[destination]
            rows = read_rows(destination)
            by_task = logger.entries_by_task("footpath_classification")
            by_type = logger.entries_by_type(EventType.request_routed)
            reports = {
                "JSONL": rows,
                "task": [entry.model_dump(mode="json") for entry in by_task],
                "type": [entry.model_dump(mode="json") for entry in by_type],
            }
            if expected:
                stamp = expected[-1]["timestamp"]
                tied = logger.entries_in_range(stamp, stamp)
                if [entry.model_dump(mode="json") for entry in tied] != [
                    record for record in expected if record["timestamp"] == stamp
                ]:
                    failures.append(f"step {step}, {destination.name}: range at {stamp}")
            for name, actual in reports.items():
                if len(actual) != len(expected) or actual != expected:
                    failures.append(
                        f"step {step}, {action} on {path.name}, {destination.name} {name}: "
                        f"expected {len(expected)} ordered records, got {len(actual)}"
                    )

    assert not failures, failures[:6]
