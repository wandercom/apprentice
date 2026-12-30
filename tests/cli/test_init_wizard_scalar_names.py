"""Check that YAML parsing preserves names entered in the setup wizard."""

from pathlib import Path

import pytest
import yaml

from apprentice.cli.init_wizard import run_wizard


@pytest.mark.parametrize(
    ("answers", "task_name", "inputs", "outputs", "matches"),
    [
        ({}, "classify_ticket", ["text"], ["category", "priority"], ["category", "priority"]),
        ({"Task name": "null"}, "null", ["text"], ["category", "priority"], ["category", "priority"]),
        (
            {"Input fields": "yes, no", "Output fields": "On, OFF", "Match fields": "OFF"},
            "classify_ticket",
            ["yes", "no"],
            ["On", "OFF"],
            ["OFF"],
        ),
        (
            {"Output fields": "a\x7fb, c\x80d, 001"},
            "classify_ticket",
            ["text"],
            ["a\x7fb", "c\x80d", "001"],
            ["a\x7fb", "c\x80d", "001"],
        ),
        (
            {"Output fields": "a\u0085b"},
            "classify_ticket",
            ["text"],
            ["a\u0085b"],
            ["a\u0085b"],
        ),
    ],
)
def test_wizard_preserves_names(answers, task_name, inputs, outputs, matches, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("apprentice.config_loader.load_config", lambda path, env: None)

    def answer(prompt):
        return next((value for label, value in answers.items() if prompt.strip().startswith(label)), "")

    monkeypatch.setattr("builtins.input", answer)
    task = yaml.safe_load(Path(run_wizard()).read_text())["tasks"][0]

    assert task["task_name"] == task_name
    assert [field["name"] for field in task["input_schema"]] == inputs
    assert [field["name"] for field in task["output_schema"]] == outputs
    assert [field["name"] for field in task["evaluators"][0]["match_fields"]] == matches
