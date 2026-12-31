"""Check which model the CLI identifies as primary when the local server is ready."""

import json
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, patch

import httpx
import pytest

from apprentice.apprentice_class import ConfidenceSnapshot, PhaseLabel
from apprentice.cli import cli


def test_fresh_task_with_ready_local_model_is_remote_only(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "signal", None)
    monkeypatch.setattr(cli, "configure_logging", lambda verbose: None)
    (tmp_path / "apprentice.yaml").write_text(
        """\
provider: {api_base_url: "https://remote.invalid", api_key: dummy, model: test}
local_model: {endpoint: "http://local.invalid", model_name: basic}
tasks:
  - task_name: sort_mail
    prompt_template: "Sort {mail}"
    input_schema: [{name: mail, type: string}]
    output_schema: [{name: folder, type: string}]
    evaluators: [{type: exact_match, match_fields: [{name: folder}]}]
    thresholds: {local_ready: 0.7, local_only: 0.9}
budget:
  max_daily_cost_usd: 10.0
  max_monthly_cost_usd: 10.0
  cost_per_input_token: 0.00001
  cost_per_output_token: 0.00002
finetuning: {backend: local_lora, model_base: basic}
audit: {}
training_data: {}
""",
        encoding="utf-8",
    )

    with (
        patch("apprentice.factory.os", environ={}),
        patch("apprentice.config_loader._UNRESOLVED_VARS", []),
        patch("apprentice.audit_log.JsonLinesAuditLogger", autospec=True),
        patch("apprentice.remote_api_client.create_remote_client"),
        patch("apprentice.local_model_server.httpx.AsyncClient", autospec=True) as client,
    ):
        client.return_value.get.return_value = httpx.Response(200, json={"models": [{"name": "basic"}]})
        assert cli.main(["--json", "status", "--task", "sort_mail"]) == 0
        client.return_value.get.assert_awaited_once_with("/api/tags", timeout=ANY)

    (task,) = json.loads(capsys.readouterr().out)["tasks"]
    assert task["task_name"] == "sort_mail"
    assert task["budget"]["budget_remaining"] == 10.0
    assert task["phase"] == {"phase_name": "bootstrapping", "confidence_score": 0.0, "is_local_primary": False}


@pytest.mark.parametrize(
    ("phase", "score", "expected"),
    [
        (PhaseLabel.bootstrapping, 0.0, False),
        (PhaseLabel.active_learning, 0.6, False),
        # A high score can precede the switch to a local responder.
        (PhaseLabel.active_learning, 0.95, False),
        (PhaseLabel.supervised, 0.8, True),
        (PhaseLabel.autonomous, 0.95, True),
    ],
)
@pytest.mark.asyncio
async def test_status_matches_report_for_ready_model(phase, score, expected):
    snapshot = ConfidenceSnapshot(
        task_name="sort_mail",
        phase=phase,
        confidence_score=score,
        local_model_available=True,
        sampling_rate=1.0,
        budget_used_usd=0.0,
        budget_remaining_usd=10.0,
        budget_exhausted=False,
        total_runs=0,
        timestamp_utc="2026-01-01T00:00:00Z",
    )
    apprentice = SimpleNamespace(
        status_all=AsyncMock(return_value=[snapshot]),
        report=lambda: SimpleNamespace(
            task_snapshots=[snapshot], global_budget_used_usd=0.0, global_budget_remaining_usd=10.0
        ),
    )

    status = await cli.execute_status(apprentice, cli.StatusArgs(task_filter="sort_mail"))
    report = await cli.execute_report(apprentice, cli.ReportArgs(), "apprentice.yaml", json_mode=True)
    status_phase = json.loads(cli.format_output(status, json_mode=True))["tasks"][0]["phase"]
    assert status_phase["phase_name"] == phase.value
    assert status_phase["confidence_score"] == score
    assert status_phase["is_local_primary"] is expected
    assert status_phase == json.loads(cli.format_output(report, json_mode=True))["tasks"][0]["phase"]

    human = cli.format_output(status, json_mode=False).splitlines()
    assert f"  Phase: {phase.value}" in human
    assert f"  Local Primary: {expected}" in human
