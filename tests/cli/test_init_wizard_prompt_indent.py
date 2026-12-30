from pathlib import Path

import pytest
import yaml

from apprentice import config_loader
from apprentice.cli.init_wizard import run_wizard


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (["  Résumé", "Ticket: {text}"], "  Résumé\nTicket: {text}\n"),
        ([], "Classify the following input.\nReturn JSON with the appropriate fields.\n\nInput: {text}\n"),
    ],
    ids=["indented-first-line", "default-prompt"],
)
def test_prompt_round_trip(monkeypatch, tmp_path, lines, expected):
    monkeypatch.chdir(tmp_path)
    answers = iter(["", "", *lines, ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers, ""))
    monkeypatch.setattr(config_loader, "load_config", lambda path, env: yaml.safe_load(path.read_text()))

    path = Path(run_wizard())
    config = yaml.safe_load(path.read_text())
    assert config["tasks"][0]["prompt_template"] == expected
