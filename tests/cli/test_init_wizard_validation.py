from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from apprentice import config_loader
from apprentice.cli.init_wizard import run_wizard


@pytest.fixture
def generated_config(monkeypatch):
    files = {}
    monkeypatch.setattr(Path, "mkdir", Mock())
    monkeypatch.setattr(Path, "write_text", lambda path, text: files.__setitem__(path, text))

    def validate(path, env):
        return yaml.safe_load(files[path])

    monkeypatch.setattr(config_loader, "load_config", validate)
    return files


def test_invalid_daily_limit_stops_setup(monkeypatch, capsys, generated_config):
    monkeypatch.setattr("builtins.input", lambda prompt: "[" if "Daily limit USD" in prompt else "")

    with pytest.raises(yaml.YAMLError) as error:
        run_wizard()

    assert "max_daily_cost_usd: [" in generated_config[Path("apprentice.yaml")]
    output = capsys.readouterr().out
    assert f"Config validation: FAILED ({error.value})" in output
    assert "Setup complete!" not in output
    assert "apprentice serve" not in output


def test_valid_defaults_complete_setup(monkeypatch, capsys, generated_config):
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    path = "custom.yaml"

    assert run_wizard(path) == path

    output = capsys.readouterr().out
    assert "Config validation: PASSED" in output
    assert "Setup complete!" in output
    assert f"apprentice serve --config {path}" in output
