"""Check that the sample skill describes the task registered by the quick start."""

from pathlib import Path

import pytest
import yaml

from apprentice.config_loader import load_config
from apprentice.skill_package import load_skill_package


@pytest.fixture(scope="module")
def sample_task_and_skill():
    config_path = Path(__file__).resolve().parents[2] / "examples" / "apprentice.yaml"
    key_ref = yaml.safe_load(config_path.read_text(encoding="utf-8"))["provider"]["api_key"]
    assert key_ref.startswith("env:")
    config = load_config(config_path, env={key_ref.removeprefix("env:"): "example-only"})

    ref = config.skill_package
    assert ref is not None
    package = load_skill_package(
        config_path.parent / ref.path,
        [config_path.parent / overlay for overlay in ref.overlays],
        environment=ref.environment,
    )
    task = next(task for task in config.tasks if task.task_name == "classify_ticket")
    skill = package.skill_for(task.task_name)
    assert skill is not None
    return task, skill


def _field_specs(fields):
    specs = {field.name: (field.type, field.required) for field in fields}
    assert len(specs) == len(fields), "Duplicate field names"
    return specs


def test_sample_skill_inputs_match_task(sample_task_and_skill):
    task, skill = sample_task_and_skill
    assert _field_specs(skill.inputs) == _field_specs(task.input_schema)


def test_sample_skill_outputs_match_task(sample_task_and_skill):
    task, skill = sample_task_and_skill
    assert _field_specs(skill.outputs) == _field_specs(task.output_schema)


def test_proposal_priority_matches_task_output(sample_task_and_skill):
    task, skill = sample_task_and_skill
    proposal = skill.action_for("propose_classification")
    assert proposal is not None
    assert _field_specs(proposal.parameters)["priority"] == _field_specs(task.output_schema)["priority"]
