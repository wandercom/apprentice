"""Offline observation and shadow recommendation pairs."""

import json
import random

import pytest
from pydantic import ValidationError

from apprentice.observer import EventType, ObservationEvent, ShadowRecommendation


@pytest.mark.parametrize("score", [-0.5, 1.5, 1.0000000000000002])
@pytest.mark.parametrize("source", ["constructor", "dict", "json"])
def test_populated_action_rejects_invalid_score(score, source):
    data = {
        "event_id": "loom-2",
        "recommendation_id": "pattern-2",
        "actual_action": {"text": "Tie red"},
        "match_score": score,
    }
    with pytest.raises(ValidationError) as error:
        if source == "constructor":
            ShadowRecommendation(**data)
        elif source == "dict":
            ShadowRecommendation.model_validate(data)
        else:
            ShadowRecommendation.model_validate_json(json.dumps(data))
    assert error.value.errors()[0]["loc"] == ("match_score",)


def assert_round_trips(model):
    assert type(model).model_validate(model.model_dump()) == model
    assert type(model).model_validate_json(model.model_dump_json()) == model


@pytest.mark.parametrize("seed", range(10))
def test_craft_pairs(seed):
    actions = random.Random(seed).choices(["Tie red", "Tie blue"], weights=[3, 1], k=50)
    for index, text in enumerate(actions):
        event = ObservationEvent(
            event_id=f"loom-{seed}-{index}",
            task_name="weave",
            event_type=EventType.user_action,
            action_data={"text": text},
            timestamp="2025-01-01T00:00:00Z",
        )
        score = (0.0, 0.5, 1.0)[index % 3]
        recommendation = ShadowRecommendation(
            event_id=event.event_id,
            recommendation_id=f"pattern-{seed}-{index}",
            recommended_action={"text": "Tie red"},
            actual_action=event.action_data,
            match_score=score,
        )
        assert recommendation.actual_action == {"text": text}
        assert recommendation.match_score == score
        assert_round_trips(event)
        assert_round_trips(recommendation)


def test_absent_and_empty_actions():
    absent = ShadowRecommendation(event_id="loom-1", recommendation_id="pattern-1")
    empty = ShadowRecommendation(event_id="loom-2", recommendation_id="pattern-2", actual_action={})
    assert absent.actual_action is None
    assert empty.actual_action == {}
    assert absent.match_score is empty.match_score is None
    assert absent.model_used == ""
    assert_round_trips(absent)
    assert_round_trips(empty)


def test_independent_defaults_and_frozen_fields():
    first, second = [
        ObservationEvent(event_id=f"loom-{i}", task_name="weave", event_type=EventType.user_action)
        for i in (1, 2)
    ]
    left = ShadowRecommendation(event_id=first.event_id, recommendation_id="pattern-1")
    right = ShadowRecommendation(event_id=second.event_id, recommendation_id="pattern-2")
    first.action_data["text"] = "Tie blue"
    first.context["row"] = 3
    left.recommended_action["text"] = "Tie red"
    assert second.action_data == second.context == {}
    assert right.recommended_action == {}
    with pytest.raises(ValidationError, match="frozen"):
        first.event_id = "loom-3"
    with pytest.raises(ValidationError, match="frozen"):
        left.match_score = 0.5
