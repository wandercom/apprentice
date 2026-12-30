"""Offline regression tests for PACT:e7215b:task_registry."""

import json
import random
from copy import deepcopy
from typing import Annotated

import pytest
from pydantic import AfterValidator, TypeAdapter, ValidationError

from apprentice.task_registry import ConfidenceThresholds, JsonSchemaDict, TaskConfig


@pytest.fixture
def schema_adapter():
    # Exercise the same field validator without constructing a task.
    return TypeAdapter(Annotated[JsonSchemaDict, AfterValidator(TaskConfig.validate_schema_structure)])


@pytest.mark.parametrize("path", ["python", "json"])
def test_replace_only_properties(schema_adapter, path):
    def validate(value):
        if path == "json":
            return schema_adapter.validate_json(json.dumps(value))
        return TaskConfig.validate_schema_structure(value)

    schema = {"type": "object", "properties": {"card": {"type": "string"}, "tray": {"type": "string"}}}
    expected = deepcopy(schema)
    accepted = validate(schema)
    assert accepted == expected
    with pytest.raises(ValueError):
        validate({**schema, "properties": ["card", "tray"]})
    assert accepted == expected


@pytest.mark.parametrize("field", ["input_schema", "output_schema"])
@pytest.mark.parametrize("path", ["python", "json"])
def test_schema_field_validation(field, path):
    # Omit required task metadata and prompts. Only errors on the two
    # supplied fields can establish whether their validators ran.
    def schema_errors(data):
        with pytest.raises(ValidationError) as exc:
            if path == "json":
                TaskConfig.model_validate_json(json.dumps(data))
            else:
                TaskConfig.model_validate(data)
        return [
            error["loc"] for error in exc.value.errors()
            if error["loc"] and error["loc"][0] in data
        ]

    schema = {"type": "object", "properties": {"card": {"type": "string"}, "tray": {"type": "string"}}}
    data = {"input_schema": schema, "output_schema": deepcopy(schema)}
    assert schema_errors(data) == []
    data[field] = {**schema, "properties": ["card", "tray"]}
    assert schema_errors(data) == [(field,)]


@pytest.mark.parametrize("seed", range(10))
def test_edit_sequence(seed, schema_adapter):
    rng = random.Random(seed)
    expected = {
        "phase1_to_phase2_example_count": rng.randint(1, 100),
        "emergency_threshold": 0.2,
        "coaching_trigger": 0.5,
        "phase2_to_phase3_correlation": 0.8,
    }
    thresholds = ConfidenceThresholds.model_validate(expected.copy())
    expected_schema = {"type": "object", "properties": {}, "additionalProperties": False}
    schema = schema_adapter.validate_python(deepcopy(expected_schema))
    accepted_arrays = []

    actions = ["add", "array", "interrupt", "lower", "upper"] * 10
    rng.shuffle(actions)
    for step, action in enumerate(actions):
        if action == "add":
            name = f"card_{step}"
            kind = rng.choice(["string", "integer", "boolean"])
            draft = deepcopy(schema)
            draft["properties"][name] = {"type": kind}
            schema = schema_adapter.validate_python(draft)
            expected_schema["properties"][name] = {"type": kind}
        elif action == "array":
            draft = {**schema, "properties": list(expected_schema["properties"])}
            # Finish the sequence even if an invalid draft is accepted.
            for path, validate, value in (
                ("python", schema_adapter.validate_python, draft),
                ("json", schema_adapter.validate_json, json.dumps(draft)),
            ):
                try:
                    validate(value)
                except ValidationError:
                    continue
                accepted_arrays.append((step, path))
        elif action == "interrupt":
            draft = deepcopy(schema)
            draft["properties"]["pending"] = {"type": "number"}
            with pytest.raises(ValidationError):
                schema_adapter.validate_json(json.dumps(draft)[:-1])
        else:
            field = "emergency_threshold" if action == "lower" else "phase2_to_phase3_correlation"
            for invalid in (0.5, 0.6 if action == "lower" else 0.4):
                with pytest.raises(ValidationError):
                    ConfidenceThresholds.model_validate({**thresholds.model_dump(), field: invalid})
            valid = rng.randrange(50) / 100 if action == "lower" else rng.randint(51, 100) / 100
            thresholds = ConfidenceThresholds.model_validate({**thresholds.model_dump(), field: valid})
            expected[field] = valid

        assert schema == expected_schema, step
        schema = schema_adapter.validate_json(schema_adapter.dump_json(schema))
        assert schema == expected_schema, step
        assert thresholds.model_dump() == expected, step
        thresholds = ConfidenceThresholds.model_validate_json(thresholds.model_dump_json())
        assert thresholds.model_dump() == expected, step

    assert not accepted_arrays, f"Array properties accepted at {accepted_arrays}"
