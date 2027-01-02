"""Exercise the documented package inspection command with a local skill package."""

import json

import pytest

from apprentice.cli import cli


@pytest.fixture
def inspect_args(tmp_path, monkeypatch):
    # Keep the CLI from replacing pytest's signal and logging handlers.
    monkeypatch.setattr(cli, "signal", None)
    monkeypatch.setattr(cli, "configure_logging", lambda verbose: None)
    path = tmp_path / "apprentice.skill.yaml"
    path.write_text("package_id: frontdesk\nskills: [{name: sort_mail}]\n", encoding="utf-8")
    return ["package", "inspect", str(path)]


def test_trailing_json_matches_global_flag(inspect_args, capsys):
    assert cli.main([*inspect_args, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["package"]["package_id"] == "frontdesk"
    assert [skill["name"] for skill in result["package"]["skills"]] == ["sort_mail"]
    assert result["validation"]["ok"] is True

    assert cli.main(["--json", *inspect_args]) == 0
    assert json.loads(capsys.readouterr().out) == result


def test_inspect_defaults_to_human_readable_output(inspect_args, capsys):
    assert cli.main(inspect_args) == 0
    output = capsys.readouterr().out
    assert "Package: frontdesk" in output
    assert "Skills: sort_mail" in output
    assert "Valid: True" in output


def test_inspect_rejects_unknown_flag(inspect_args, capsys):
    assert cli.main([*inspect_args, "--json", "--unknown"]) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "--unknown" in output.err
