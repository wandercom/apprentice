from pathlib import Path

import pytest
import yaml

from apprentice import config_loader
from apprentice.cli.init_wizard import run_wizard


def _wizard_names(monkeypatch, tmp_path, task="", inputs="", outputs="", matches=""):
    monkeypatch.chdir(tmp_path)
    answers = iter([task, "", "", inputs, outputs, "", matches])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers, ""))
    # Check the YAML before the loader applies its separate naming rules.
    monkeypatch.setattr(config_loader, "load_config", lambda path, env: yaml.safe_load(path.read_text()))

    path = Path(run_wizard())
    parsed = yaml.safe_load(path.read_text())["tasks"][0]
    return (
        parsed["task_name"],
        [field["name"] for field in parsed["input_schema"]],
        [field["name"] for field in parsed["output_schema"]],
        [field["name"] for field in parsed["evaluators"][0]["match_fields"]],
    )


def test_scalar_names_and_default_matches(monkeypatch, tmp_path):
    names = _wizard_names(monkeypatch, tmp_path, "null", "yes, no", "001, false")
    assert names == ("null", ["yes", "no"], ["001", "false"], ["001", "false"])


@pytest.mark.parametrize("char", ["\x00", "\x1f", "\x7f", "\x81", "\x85", "\u2028", "\u2029", '"', "\\", "🌱"])
def test_embedded_characters(monkeypatch, tmp_path, char):
    name = f"left {char} right"
    names = _wizard_names(monkeypatch, tmp_path, name, name, f"other, {name}", name)
    assert names == (name, [name], ["other", name], [name])


def test_default_names(monkeypatch, tmp_path):
    assert _wizard_names(monkeypatch, tmp_path) == (
        "classify_ticket",
        ["text"],
        ["category", "priority"],
        ["category", "priority"],
    )


def test_scalar_names_load_as_strings(monkeypatch, tmp_path):
    # Both the wizard and the explicit load replace the loader's tracking list.
    monkeypatch.setattr(config_loader, "_UNRESOLVED_VARS", [])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TEST_PROVIDER_KEY", "dummy")
    answers = iter(["null", "", "Read {yes}", "", "yes", "true, false", "", "", "", "TEST_PROVIDER_KEY"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers, ""))

    path = Path(run_wizard())
    task = config_loader.load_config(path).tasks[0]

    assert task.task_name == "null"
    assert [field.name for field in task.input_schema] == ["yes"]
    assert [field.name for field in task.output_schema] == ["true", "false"]
    assert [field.name for field in task.evaluators[0].match_fields] == ["true", "false"]
