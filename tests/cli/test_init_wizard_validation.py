from contextlib import redirect_stdout
from io import StringIO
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
    monkeypatch.setattr(Path, "read_text", lambda path, **kwargs: files[path])

    def validate(path, env):
        return yaml.safe_load(path.read_text(encoding="utf-8"))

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


def test_piped_crlf_prompt_completes_setup(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    answers = "\r\n" * 2 + "Classify this:\r\n{text}\r\n" + "\r\n" * 12
    monkeypatch.setattr("sys.stdin", StringIO(answers))

    def validate(path, env):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert config["tasks"][0]["prompt_template"] == "Classify this:\n{text}\n"

    monkeypatch.setattr(config_loader, "load_config", validate)
    assert run_wizard("custom.yaml") == "custom.yaml"
    output = capsys.readouterr().out
    assert "Config validation: PASSED" in output
    assert "Setup complete!" in output


def test_overwritten_config_stops_first_wizard(monkeypatch, capsys, generated_config):
    shared = Path("shared.yaml")
    monkeypatch.setattr("builtins.input", lambda prompt: "[" if "Daily limit USD" in prompt else "")
    write = Path.write_text
    second_output = StringIO()
    second_config = None

    def write_then_run_second(path, text):
        nonlocal second_config
        write(path, text)
        assert path == shared
        assert "max_daily_cost_usd: [" in text
        monkeypatch.setattr(Path, "write_text", write)
        monkeypatch.setattr("builtins.input", lambda prompt: "")
        with redirect_stdout(second_output):
            assert run_wizard(str(shared)) == str(shared)
        second_config = generated_config[shared]

    monkeypatch.setattr(Path, "write_text", write_then_run_second)
    with pytest.raises(ValueError, match="changed before validation"):
        run_wizard(str(shared))

    output = capsys.readouterr().out
    assert "Config validation: FAILED" in output
    assert "PASSED" not in output
    assert "Setup complete!" not in output
    assert "Config validation: PASSED" in second_output.getvalue()
    assert "Setup complete!" in second_output.getvalue()
    assert generated_config[shared] == second_config
    assert yaml.safe_load(generated_config[shared])["budget"]["max_daily_cost_usd"] == 10.0
