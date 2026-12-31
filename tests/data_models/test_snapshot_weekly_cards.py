"""Offline JSON regression tests for independent weekly confidence snapshots."""

import json
from datetime import UTC, datetime, timedelta, timezone
from random import Random

import pytest
from pydantic import ValidationError

from src.data_models import ConfidenceSnapshot, Phase, deserialize_model, serialize_model, validate_model


def _direct(card):
    return ConfidenceSnapshot.model_validate_json(card.model_dump_json())


def _wrapped(card):
    return deserialize_model(serialize_model(card), "ConfidenceSnapshot")


def _check_card(card, expected):
    assert isinstance(card, ConfidenceSnapshot)
    assert card.last_updated.utcoffset() is not None
    assert card.last_updated.astimezone(UTC) == expected.last_updated.astimezone(UTC)
    assert card == expected


@pytest.mark.parametrize("round_trip", [_direct, _wrapped])
def test_offset_seconds_preserve_noon_utc(round_trip):
    original = ConfidenceSnapshot(
        task_id="seed",
        score=0.0,
        phase=Phase.PHASE_1_REMOTE_ONLY,
        sample_count=0,
        threshold_phase2=0.5,
        threshold_phase3=0.75,
        last_updated=datetime.fromisoformat("2025-01-06T12:00:30+00:00:30"),
    )
    assert original.last_updated.astimezone(UTC) == datetime(2025, 1, 6, 12, tzinfo=UTC)
    _check_card(round_trip(original), original)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("round_trip", [_direct, _wrapped])
def test_weekly_cards(seed, round_trip):
    rng = Random(seed)
    monday = datetime(2025, 1, 6, 12, tzinfo=UTC)
    levels = (
        (0.0, Phase.PHASE_1_REMOTE_ONLY),
        (0.5, Phase.PHASE_2_SAMPLING),
        (0.75, Phase.PHASE_3_LOCAL_PRIMARY),
        (1.0, Phase.PHASE_3_LOCAL_PRIMARY),
    )
    cards = [
        ConfidenceSnapshot(
            task_id=f"week-{week}",
            score=score,
            phase=phase,
            sample_count=week % 2,
            threshold_phase2=0.5,
            threshold_phase3=0.75,
            last_updated=monday + timedelta(weeks=week),
            trend=week / 8,
        )
        for week, (score, phase) in enumerate(levels)
    ]
    checks = [("initial", card, round_trip(card)) for card in cards]
    actions = rng.choices(("rescore", "sample", "offset", "read"), weights=(3, 2, 4, 1), k=50)
    for step, action in enumerate(actions, start=1):
        week = rng.randrange(len(cards))
        card = cards[week]
        if action == "rescore":
            score, phase = rng.choice(levels)
            cards[week] = card.model_copy(update={"score": score, "phase": phase})
        elif action == "sample":
            cards[week] = card.model_copy(update={"sample_count": 1 - card.sample_count})
        elif action == "offset":
            zone = timezone(timedelta(seconds=rng.choice((0, 19800, -14400, 30, -30))))
            local = card.last_updated.astimezone(zone)
            cards[week] = card.model_copy(update={"last_updated": local})
        checks.append((f"{step} {action}", cards[week], round_trip(cards[week])))

    # Recheck earlier versions after all edits to catch changes to independent cards.
    failures = []
    for label, expected, restored in checks:
        try:
            _check_card(restored, expected)
        except AssertionError as error:
            failures.append(f"{label} {expected.task_id} ({expected.last_updated.isoformat()}): {error}")
    if failures:
        pytest.fail("\n".join(failures))


@pytest.mark.parametrize("round_trip", [_direct, _wrapped])
@pytest.mark.parametrize(
    "timestamp",
    [
        "0001-01-01T00:00:00+00:00:30",
        "9999-12-31T23:59:59-00:00:30",
        "0001-01-01T00:01:00+23:59:30",
        "9999-12-31T23:58:59-23:59:30",
        "0001-01-01T00:00:00+23:59:30",
        "9999-12-31T23:59:59-23:59:30",
    ],
)
def test_offset_seconds_at_datetime_limits(round_trip, timestamp):
    original = ConfidenceSnapshot(
        task_id="seed",
        score=0.0,
        phase=Phase.PHASE_1_REMOTE_ONLY,
        sample_count=0,
        threshold_phase2=0.5,
        threshold_phase3=0.75,
        last_updated=datetime.fromisoformat(timestamp),
    )
    # Aware datetime equality compares instants even when UTC is out of range.
    assert round_trip(original) == original


@pytest.mark.parametrize("timestamp", ["0001-01-01T00:00:00+23:59:59", "9999-12-31T23:59:59-23:59:59"])
def test_validate_serialized_snapshot_at_offset_limits(timestamp):
    original = ConfidenceSnapshot(
        task_id="seed",
        score=0.0,
        phase=Phase.PHASE_1_REMOTE_ONLY,
        sample_count=0,
        threshold_phase2=0.5,
        threshold_phase3=0.75,
        last_updated=datetime.fromisoformat(timestamp),
    )
    payload = serialize_model(original)
    assert deserialize_model(payload, "ConfidenceSnapshot") == original
    decoded = json.loads(payload)
    assert validate_model(decoded, "ConfidenceSnapshot") == []

    fields = original.model_dump()
    fields["last_updated"] = decoded["last_updated"]
    with pytest.raises(ValidationError, match="last_updated"):
        ConfidenceSnapshot(**fields)
