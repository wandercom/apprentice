"""Offline JSON regression tests for independent weekly confidence snapshots."""

from datetime import UTC, datetime, timedelta, timezone
from random import Random

import pytest

from src.data_models import ConfidenceSnapshot, Phase, deserialize_model, serialize_model


def _round_trips(card):
    direct = ConfidenceSnapshot.model_validate_json(card.model_dump_json())
    wrapped = deserialize_model(serialize_model(card), "ConfidenceSnapshot")
    return direct, wrapped


def _check_card(card, expected):
    assert isinstance(card, ConfidenceSnapshot)
    assert card.last_updated.utcoffset() is not None
    assert card.last_updated.astimezone(UTC) == expected.last_updated.astimezone(UTC)
    assert card == expected


def test_offset_seconds_preserve_noon_utc():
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
    for restored in _round_trips(original):
        _check_card(restored, original)


@pytest.mark.parametrize("seed", range(10))
def test_weekly_cards(seed):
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
    checks = [(card, _round_trips(card)) for card in cards]
    actions = rng.choices(("rescore", "sample", "offset", "read"), weights=(3, 2, 4, 1), k=50)
    for action in actions:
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
        checks.append((cards[week], _round_trips(cards[week])))

    # Recheck earlier versions after all edits to catch changes to independent cards.
    for expected, restored_pair in checks:
        for restored in restored_pair:
            _check_card(restored, expected)
