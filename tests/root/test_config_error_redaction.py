import traceback

import pytest

from apprentice.root.composition import (
    InitializationError,
    InitializationPhase,
    initialize_composition_root,
)


async def test_config_parse_error_hides_alias_and_keeps_location(tmp_path):
    config = tmp_path / "config.yaml"
    key = "FAKE-PLUM-42"
    config.write_text(f"external:\n  remote:\n    api_key: *{key}\n", encoding="utf-8")

    with pytest.raises(InitializationError) as caught:
        await initialize_composition_root(str(config), env={})

    error = caught.value
    assert error.failed_phase == InitializationPhase.CONFIG_PARSE
    assert "Config parse error" in error.message
    assert "line 3, column 14" in error.message
    assert error.__context__ is None
    assert key not in error.message
    assert key not in error.cause
    assert key not in "".join(traceback.format_exception(error))


async def test_config_parse_error_without_location_hides_input(tmp_path):
    config = tmp_path / "config.yaml"
    key = "FAKE-PLUM-42"
    config.write_text(f"api_key: {key}\x00\n", encoding="utf-8")

    with pytest.raises(InitializationError) as caught:
        await initialize_composition_root(str(config), env={})

    error = caught.value
    assert error.failed_phase == InitializationPhase.CONFIG_PARSE
    assert error.message == error.cause == "Config parse error"
    assert key not in error.cause
    assert key not in "".join(traceback.format_exception(error))


async def test_config_directory_reports_read_error():
    with pytest.raises(InitializationError) as caught:
        await initialize_composition_root(".", env={})

    error = caught.value
    assert error.failed_phase == InitializationPhase.CONFIG_PARSE
    assert error.message == error.cause == "Config read error: path is a directory"
    assert error.__context__ is None


@pytest.mark.parametrize("failure, reason", [(PermissionError, "permission denied"), (OSError, "I/O failure")])
async def test_config_read_error_hides_raw_details(monkeypatch, tmp_path, failure, reason):
    config = tmp_path / "config.yaml"
    config.touch()
    key = "FAKE-PLUM-42"

    def fail_open(*args, **kwargs):
        raise failure(key)

    with monkeypatch.context() as patch:
        patch.setattr("apprentice.root.composition.open", fail_open, raising=False)
        with pytest.raises(InitializationError) as caught:
            await initialize_composition_root(str(config), env={})

    error = caught.value
    assert error.failed_phase == InitializationPhase.CONFIG_PARSE
    assert error.message == error.cause == f"Config read error: {reason}"
    assert error.__context__ is None
    assert key not in "".join(traceback.format_exception(error))


async def test_quoted_alias_reaches_config_validation(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text('external:\n  remote:\n    api_key: "*FAKE-PLUM-42"\n', encoding="utf-8")

    with pytest.raises(InitializationError, match="Config validation failed: missing required sections"):
        await initialize_composition_root(str(config), env={})


async def test_invalid_timestamp_hides_constructor_error(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("api_key: 2025-13-01\n", encoding="utf-8")

    with pytest.raises(InitializationError) as caught:
        await initialize_composition_root(str(config), env={})

    error = caught.value
    assert error.failed_phase == InitializationPhase.CONFIG_PARSE
    assert error.message == error.cause == "Config parse error"
    assert "ValueError" not in "".join(traceback.format_exception(error))
