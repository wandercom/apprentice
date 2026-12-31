"""Offline JSON regression tests for independent weekly confidence snapshots."""

import json
from datetime import UTC, datetime, timedelta, timezone
from random import Random

import pytest
from pydantic import Field, ValidationError

from src.data_models import (
    ConfidenceSnapshot,
    Phase,
    create_confidence_snapshot,
    deserialize_model,
    serialize_model,
    validate_model,
)


def _direct(card):
    return ConfidenceSnapshot.model_validate_json(card.model_dump_json())


def _wrapped(card):
    return deserialize_model(serialize_model(card), "ConfidenceSnapshot")


def _as_any(card):
    return ConfidenceSnapshot.model_validate_json(card.model_dump_json(serialize_as_any=True))


def _as_any_round_trip(card):
    payload = card.model_dump_json(serialize_as_any=True, round_trip=True)
    return ConfidenceSnapshot.model_validate_json(payload)


def _check_card(card, expected):
    assert isinstance(card, ConfidenceSnapshot)
    assert card.last_updated.utcoffset() is not None
    assert card.last_updated.astimezone(UTC) == expected.last_updated.astimezone(UTC)
    assert card == expected


@pytest.mark.parametrize("round_trip", [_direct, _wrapped, _as_any, _as_any_round_trip])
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


@pytest.mark.parametrize("round_trip", [_direct, _wrapped])
@pytest.mark.parametrize("offset_us", [-1, 1])
def test_repeated_round_trips_at_midnight(round_trip, offset_us):
    midnight = datetime(2025, 1, 6, tzinfo=UTC)
    zone = timezone(timedelta(microseconds=offset_us))
    original = create_confidence_snapshot("seed", 0.75, 1, 0.5, 0.75, last_updated=midnight.astimezone(zone))
    restored = original
    for _ in range(2):
        restored = round_trip(restored)
        _check_card(restored, original)


@pytest.mark.parametrize("serialize_as_any", [False, True])
def test_timestamp_serialization_respects_mode_and_selected_fields(serialize_as_any):
    timestamp = datetime.fromisoformat("2025-01-06T11:59:30-00:00:30")
    card = create_confidence_snapshot("seed", 0.0, 0, 0.5, 0.75, last_updated=timestamp)

    native = card.model_dump(include={"last_updated"}, serialize_as_any=serialize_as_any)
    assert native == {"last_updated": timestamp}
    selected = card.model_dump_json(include={"task_id"}, serialize_as_any=serialize_as_any)
    assert json.loads(selected) == {"task_id": "seed"}
    decoded = card.model_dump(mode="json", serialize_as_any=serialize_as_any)
    _check_card(ConfidenceSnapshot.model_validate(decoded, strict=False), card)


@pytest.mark.parametrize("serialize_as_any", [False, True])
@pytest.mark.parametrize("timestamp", ["2025-01-06T12:00:30+00:00:30", "0001-01-01T00:00:00+23:59:59"])
def test_aliased_timestamp_preserves_instant(timestamp, serialize_as_any):
    class AliasedSnapshot(ConfidenceSnapshot):
        last_updated: datetime = Field(alias="lastUpdated")

    card = AliasedSnapshot(
        task_id="seed",
        score=0.0,
        phase=Phase.PHASE_1_REMOTE_ONLY,
        sample_count=0,
        threshold_phase2=0.5,
        threshold_phase3=0.75,
        lastUpdated=datetime.fromisoformat(timestamp),
    )
    payload = card.model_dump_json(by_alias=True, serialize_as_any=serialize_as_any)
    restored = AliasedSnapshot.model_validate_json(payload)
    assert restored.last_updated == card.last_updated
    assert restored == card
    assert card.model_dump(mode="json", by_alias=True, serialize_as_any=serialize_as_any) == json.loads(payload)


def test_aware_datetime_validator_accepts_factory_timestamp():
    timestamp = datetime.fromisoformat("2025-01-06T12:00:30+00:00:30")
    snapshot = create_confidence_snapshot("seed", 0.0, 0, 0.5, 0.75, last_updated=timestamp)

    assert ConfidenceSnapshot.validate_aware_datetime(snapshot.last_updated) is snapshot.last_updated
    assert ConfidenceSnapshot.validate_aware_datetime(v=snapshot.last_updated) is snapshot.last_updated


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


@pytest.fixture(
    params=[
        "0001-01-01T00:00:00+00:00:30",
        "9999-12-31T23:59:59-00:00:30",
        "0001-01-01T00:01:00+23:59:30",
        "9999-12-31T23:58:59-23:59:30",
        # No whole-minute offset can represent these instants within years 1–9999.
        "0001-01-01T00:00:00+23:59:59",
        "9999-12-31T23:59:59-23:59:59",
        "0001-01-01T00:00:00+23:59:00.000001",
        "9999-12-31T23:59:59.999999-23:59:00.000001",
    ]
)
def boundary_snapshot(request):
    return ConfidenceSnapshot(
        task_id="seed",
        score=0.0,
        phase=Phase.PHASE_1_REMOTE_ONLY,
        sample_count=0,
        threshold_phase2=0.5,
        threshold_phase3=0.75,
        last_updated=datetime.fromisoformat(request.param),
    )


@pytest.mark.parametrize("round_trip", [_direct, _wrapped, _as_any, _as_any_round_trip])
def test_offset_seconds_at_datetime_limits(boundary_snapshot, round_trip):
    # Aware equality compares instants even when astimezone(UTC) would overflow.
    assert round_trip(boundary_snapshot) == boundary_snapshot


def test_validate_decoded_boundary_snapshot(boundary_snapshot):
    decoded = json.loads(serialize_model(boundary_snapshot))
    assert validate_model(decoded, "ConfidenceSnapshot") == []


def test_restore_decoded_boundary_snapshot(boundary_snapshot):
    decoded = json.loads(serialize_model(boundary_snapshot))
    assert ConfidenceSnapshot.model_validate(decoded, strict=False) == boundary_snapshot


def test_boundary_timestamp_string_rejected_by_constructor(boundary_snapshot):
    # Keep the Python Phase enum so only the timestamp can fail strict validation.
    fields = boundary_snapshot.model_dump()
    fields["last_updated"] = json.loads(serialize_model(boundary_snapshot))["last_updated"]
    with pytest.raises(ValidationError) as exc:
        ConfidenceSnapshot(**fields)
    assert [error["loc"] for error in exc.value.errors()] == [("last_updated",)]


def test_caller_context_cannot_relax_strict_timestamp_validation(boundary_snapshot):
    fields = boundary_snapshot.model_dump()
    fields["last_updated"] = json.loads(serialize_model(boundary_snapshot))["last_updated"]
    with pytest.raises(ValidationError) as exc:
        ConfidenceSnapshot.model_validate(fields, strict=True, context="decoded_json")
    assert [error["loc"] for error in exc.value.errors()] == [("last_updated",)]


def _from_strings(card):
    row = json.loads(card.model_dump_json(), parse_int=str, parse_float=str)
    return ConfidenceSnapshot.model_validate_strings(row)


@pytest.mark.parametrize("score", [0.0, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("sample_count", [0, 1])
@pytest.mark.parametrize("offset_minutes", [0, 330, -240])
def test_factory_snapshot_from_strings(score, sample_count, offset_minutes):
    zone = timezone(timedelta(minutes=offset_minutes))
    noon = datetime(2025, 1, 6, 12, tzinfo=UTC)
    card = create_confidence_snapshot("seed", score, sample_count, 0.5, 0.75, last_updated=noon.astimezone(zone))
    _check_card(_from_strings(card), card)


def test_boundary_snapshot_from_strings(boundary_snapshot):
    assert _from_strings(boundary_snapshot) == boundary_snapshot
