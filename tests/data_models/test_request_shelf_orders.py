"""Offline TaskRequest validation and round trips for synthetic shelf orders."""

from datetime import datetime, timedelta, timezone, tzinfo
from random import Random
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from apprentice.data_models import TaskRequest, deserialize_model, serialize_model, validate_model


class MissingOffset(tzinfo):
    def utcoffset(self, dt):
        return None

    def dst(self, dt):
        return None


def order(code, zone):
    return {
        "request_id": code,
        "task_id": "lend",
        "input_data": {"code": code, "branch": {"labels": []}},
        "created_at": datetime(2025, 1, 2, 12, tzinfo=zone),
    }


def assert_rejected(data, field):
    with pytest.raises(ValidationError) as exc:
        TaskRequest(**data)
    assert [error["loc"] for error in exc.value.errors()] == [(field,)]


def test_constructor_rejects_missing_offset():
    assert_rejected(order("p0", MissingOffset()), "created_at")


def test_validate_model_reports_missing_offset():
    errors = validate_model(order("p0", MissingOffset()), "TaskRequest")
    assert [error.field for error in errors] == ["created_at"]


@pytest.mark.parametrize(("month", "hours"), [(1, -5), (7, -4)])
def test_accepts_date_dependent_offset(month, hours):
    zone = ZoneInfo("America/New_York")
    assert zone.utcoffset(None) is None
    data = order("p0", zone)
    data["created_at"] = data["created_at"].replace(month=month)

    request = TaskRequest(**data)
    assert validate_model(data, "TaskRequest") == []
    assert request.created_at.utcoffset() == timedelta(hours=hours)
    restored = deserialize_model(serialize_model(request), "TaskRequest")
    assert restored.created_at.isoformat() == data["created_at"].isoformat()


@pytest.mark.parametrize("seed", range(10))
def test_shelf_orders(seed):
    rng = Random(seed)
    zones = [timezone.utc, timezone(timedelta(hours=-6)), timezone(timedelta(hours=5, minutes=30))]
    orders = [TaskRequest(**order(f"p{i}", zone)) for i, zone in enumerate(zones)]
    codes = ["p0", "p1", "p2"]
    labels = [[], [], []]
    snapshots = []

    for step in range(50):
        i = rng.randrange(len(orders))
        current = orders[i]
        action = rng.choice(["recode", "label", "clear", "snapshot", "reload"])
        if action == "recode":
            codes[i] = f"item-{step}"
            current.model_copy().input_data["code"] = codes[i]
        elif action == "label":
            label = f"shelf-{step}"
            current.model_copy().input_data["branch"]["labels"].append(label)
            labels[i].append(label)
        elif action == "clear":
            current.input_data["branch"]["labels"].clear()
            labels[i].clear()
        elif action == "snapshot":
            snapshots.append((current.model_copy(deep=True), codes[i], labels[i].copy()))
        else:
            orders[i] = deserialize_model(serialize_model(current), "TaskRequest")

        for snapshot, code, saved_labels in snapshots:
            assert snapshot.input_data == {"code": code, "branch": {"labels": saved_labels}}

        for index, request in enumerate(orders):
            expected = order(f"p{index}", zones[index])
            expected["metadata"] = {}
            expected["input_data"] = {"code": codes[index], "branch": {"labels": labels[index]}}
            assert validate_model(request.model_dump(), "TaskRequest") == []
            for _ in range(2):
                assert request.model_dump() == expected
                assert request.created_at.utcoffset() == expected["created_at"].utcoffset()
                request = deserialize_model(serialize_model(request), "TaskRequest")
            assert request.model_dump() == expected
            assert request.created_at.utcoffset() == expected["created_at"].utcoffset()

        invalid = current.model_dump()
        field = rng.choice(["created_at", "input_data"])
        invalid[field] = current.created_at.replace(tzinfo=None) if field == "created_at" else []
        assert_rejected(invalid, field)
        assert [error.field for error in validate_model(invalid, "TaskRequest")] == [field]
