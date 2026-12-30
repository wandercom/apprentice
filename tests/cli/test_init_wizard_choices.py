"""Regression tests for evaluator selection during interactive setup."""

from pathlib import Path

import pytest
import yaml

from apprentice.cli.init_wizard import run_wizard


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        (["regex_mach", "regex_match"], "regex_match"),
        ([""], "exact_match"),
        (["regex_match"], "regex_match"),
    ],
)
def test_wizard_evaluator_choice(answers, expected, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    # Keep unresolved API keys from the generated config out of shared loader state.
    monkeypatch.setattr("apprentice.config_loader.load_config", lambda path, env: None)
    responses = iter(answers)
    prompts = []

    def answer(prompt):
        if prompt.strip().startswith("Evaluator "):
            prompts.append(prompt)
            return next(responses)
        return ""

    monkeypatch.setattr("builtins.input", answer)
    config = yaml.safe_load(Path(run_wizard()).read_text())

    assert len(prompts) == len(answers)
    assert config["tasks"][0]["evaluators"][0]["type"] == expected
    output = capsys.readouterr().out
    if len(answers) > 1:
        assert "Must be one of: exact_match/semantic_similarity/llm_judge/regex_match/json_schema_match" in output
    else:
        assert "Must be one of:" not in output
