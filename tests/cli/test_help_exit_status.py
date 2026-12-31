"""Check the CLI's exit status and output for help and usage errors."""

from unittest.mock import patch

import pytest

from apprentice.cli import cli


@pytest.fixture(autouse=True)
def isolated_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Leave the test runner's SIGPIPE handler in place.
    monkeypatch.setattr(cli, "signal", None)


@pytest.mark.parametrize("columns", ["24", "80"])
@pytest.mark.parametrize("flag", ["-h", "--help"])
@pytest.mark.parametrize("command", [pytest.param("", id="root")] + [cmd.value for cmd in cli.SubcommandName])
def test_help_succeeds_without_config(command, flag, columns, monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", columns)
    argv = [command, flag] if command else [flag]
    with patch.object(cli, "load_config") as load_config:
        assert cli.main(argv) == 0

    load_config.assert_not_called()
    output = capsys.readouterr()
    program = f"apprentice {command}" if command else "apprentice"
    assert output.out.startswith((f"usage: {program} ", f"usage: {program}\n"))
    assert "--help" in output.out
    assert output.err == ""


@pytest.mark.parametrize(
    ("argv", "diagnostic"),
    [
        (["unknown-command"], "unknown-command"),
        (["status", "--unknown"], "--unknown"),
        (["package", "inspect"], "required: path"),
    ],
)
def test_usage_errors_still_exit_two(argv, diagnostic, capsys):
    assert cli.main(argv) == 2

    output = capsys.readouterr()
    assert output.out == ""
    assert "error:" in output.err
    assert diagnostic in output.err
