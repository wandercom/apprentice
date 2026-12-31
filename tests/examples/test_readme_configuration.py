"""Check the standalone two-task configuration published in the README."""

import re
from pathlib import Path

from apprentice.config_loader import EvaluatorTypeName, FinetuningBackendName, load_config


def test_readme_configuration(tmp_path: Path) -> None:
    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    section = readme.partition("\n## Configuration\n")[2].partition("\n##")[0]
    block = re.search(r"^```yaml\n(.*?)^```$", section, re.MULTILINE | re.DOTALL)
    assert block, "Missing YAML example under ## Configuration in README.md"

    path = tmp_path / "apprentice.yaml"
    path.write_text(block.group(1), encoding="utf-8")
    api_key = "example-only"
    config = load_config(path, env={"ANTHROPIC_API_KEY": api_key})

    # The server uses the first task's phase thresholds for both tasks.
    assert [task.task_name for task in config.tasks] == ["classify_ticket", "extract_entities"]
    classify, extract = config.tasks
    assert classify.min_training_examples == 50
    assert classify.thresholds.local_ready == 0.70
    assert classify.thresholds.local_only == 0.85
    assert extract.min_training_examples == 100
    assert extract.thresholds.local_ready == 0.75
    assert extract.thresholds.local_only == 0.90

    for task in config.tasks:
        assert task.evaluators[0].type == EvaluatorTypeName.exact_match
    assert config.finetuning.backend == FinetuningBackendName.local_lora
    assert config.budget.max_daily_cost_usd == 10
    assert config.budget.max_monthly_cost_usd == 150
    assert config.provider.api_key.get_secret_value() == api_key
