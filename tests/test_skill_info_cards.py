"""Exercise SkillInfo through its public JSON representation."""

import json
import math
import random
import sys

import pytest
from pydantic import TypeAdapter, ValidationError

from apprentice.wos_models import SkillInfo


@pytest.mark.parametrize("literal", ["1e309", "-1e309"])
def test_overflow_cannot_round_trip_as_null(literal):
    raw = '{"name":"","phase":"","confidence":' + literal + '}'
    with pytest.raises(ValidationError) as error:
        SkillInfo.model_validate_json(raw)
    # Older JSON parsers reject the number before field validation.
    detail = error.value.errors()[0]
    assert (detail["loc"], detail["type"]) in {
        ((), "json_invalid"),
        (("confidence",), "finite_number"),
    }


def read_card(raw):
    data = json.loads(raw)
    value = data.get("confidence")
    if isinstance(value, float) and 0 < abs(value) < sys.float_info.min:
        # Some early v2 parsers reject subnormal literals even for a plain float.
        # Probe independently so a SkillInfo validation error always fails the test.
        try:
            TypeAdapter(float).validate_json(json.dumps(value))
        except ValidationError as error:
            assert error.errors()[0]["type"] == "json_invalid"
            return SkillInfo.model_validate(data)
    return SkillInfo.model_validate_json(raw)


def check_card(card, expected):
    assert card.model_dump() == expected
    raw = card.model_dump_json()
    assert json.loads(raw) == expected
    restored = read_card(raw)
    assert restored.model_dump() == expected
    return restored


@pytest.mark.parametrize("seed", range(10))
def test_independent_card_histories(seed):
    rng = random.Random(seed)
    initial = [{"name": f" card {i} ", "phase": "", "confidence": None} for i in range(4)]
    cards = [SkillInfo.model_validate_json(json.dumps(item)) for item in initial]
    expected = initial.copy()
    histories = [[] for _ in cards]

    limit = sys.float_info.max
    values = [
        -limit, math.nextafter(-limit, 0), math.nextafter(0, -1), 0.0,
        math.nextafter(0, 1), math.nextafter(1, 0), 1.0, math.nextafter(1, 2),
        math.nextafter(limit, 0), limit,
    ]
    # Each card gets a write, an interrupted edit, a retry, a clear and an omission.
    actions = []
    for i in range(4):
        edit = {"name": f" Δ\n{i} ", "phase": f" Phase-{seed} ", "confidence": values[i]}
        actions.extend([
            (i, edit, None),
            (i, {"confidence": []}, "confidence"),
            (i, edit, None),
            (i, {"confidence": None}, None),
            (i, {"confidence": values[-1]}, None),
            (i, {}, None),
        ])
    tail = [({"confidence": value}, None) for value in values]
    tail.extend([({"name": {}}, "name"), ({"phase": None}, "phase"), ({"confidence": "bad"}, "confidence")])
    for n in range(50 - len(actions) - len(tail)):
        tail.append(({"name": "", "phase": f"p{n}", "confidence": rng.uniform(-5, 5)}, None))
    rng.shuffle(tail)
    actions.extend((rng.randrange(4), patch, invalid) for patch, invalid in tail)

    for index, patch, invalid in actions:
        payload = {key: expected[index][key] for key in ("name", "phase")}
        payload.update(patch)
        raw = json.dumps(payload)
        if invalid:
            with pytest.raises(ValidationError) as error:
                SkillInfo.model_validate_json(raw)
            assert error.value.errors()[0]["loc"] == (invalid,)
        else:
            cards[index] = read_card(raw)
            assert ("confidence" in cards[index].model_fields_set) == ("confidence" in payload)
            expected[index] = {"confidence": None, **payload}
            histories[index].append(patch)

        # Replay the same prefix grouped by card, preserving only each card's local order.
        for i in reversed(range(4)):
            cards[i] = check_card(cards[i], expected[i])
            replay = SkillInfo(**initial[i])
            for change in histories[i]:
                data = replay.model_dump(exclude={"confidence"})
                replay = read_card(json.dumps(data | change))
            check_card(replay, expected[i])
