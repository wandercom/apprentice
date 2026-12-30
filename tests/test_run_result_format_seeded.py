"""Regression coverage for unsuccessful task summaries."""

import json
import random

import pytest

from apprentice.cli.cli import format_output
from apprentice.cli.cli_models import RunResult


def test_unsuccessful_summary_strips_final_newline():
    result = RunResult(task_name="arch", output={}, success=False, error_message="wet\n")
    assert format_output(result, False) == "Task: arch\nSuccess: False\nError: wet"


@pytest.mark.parametrize("seed", range(10))
def test_unsuccessful_renderings(seed):
    rng = random.Random(seed)
    errors = ("wet\n", "dry\n\n", "cold\r\n", "first\nsecond", "quiet", "", None)
    failures = []

    for step, error in enumerate(rng.choices(errors, weights=(5, 3, 3, 2, 2, 1, 1), k=50)):
        result = RunResult(task_name="arch", output={"steps": [step]}, success=False, error_message=error)
        before = result.model_copy(deep=True)
        previous = {}

        # Interleave modes to catch changes that affect a subsequent rendering.
        for json_mode in (False, True, False, True):
            rendered = format_output(result, json_mode)
            assert result == before, (step, json_mode)
            if json_mode:
                assert json.loads(rendered) == before.model_dump(), step
            assert rendered == previous.setdefault(json_mode, rendered), (step, json_mode)
            # Collect newline failures so all 50 actions run even on the faulty formatter.
            if rendered.endswith(("\r", "\n")):
                failures.append((step, json_mode, rendered))

    assert not failures, f"Trailing newlines for seed {seed}: {failures}"
