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
    errors = ("wet\n", "dry\n\n", "cold\r\n", "first\nsecond", "quiet", "", None, "one\ntwo\n")
    failures = []

    for step, error in enumerate(rng.choices(errors, weights=(5, 3, 3, 2, 2, 1, 1, 2), k=50)):
        result = RunResult(task_name="arch", output={"steps": [step]}, success=False, error_message=error)
        before = result.model_copy(deep=True)
        detail = "Error: " + error.rstrip("\r\n") if error else f"Output: {before.output}"
        expected = f"Task: arch\nSuccess: False\n{detail}"
        previous = {}

        # Interleave modes to catch changes that affect a subsequent rendering.
        for json_mode in (False, True, False, True):
            rendered = format_output(result, json_mode)
            assert result == before, (step, json_mode)
            if json_mode:
                assert json.loads(rendered) == before.model_dump(), step
            else:
                # Check content separately so terminal newlines are reported after all actions.
                assert rendered.rstrip("\r\n") == expected, step
            assert rendered == previous.setdefault(json_mode, rendered), (step, json_mode)
            # Collect newline failures so all 50 actions run even on the faulty formatter.
            if rendered.endswith(("\r", "\n")):
                failures.append((step, json_mode, rendered))

    assert not failures, f"Seed {seed}: {len(failures)} trailing newlines, first: {failures[0]!r}"
