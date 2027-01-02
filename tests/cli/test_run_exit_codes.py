"""Check the run command's exit status and output without calling a model."""

import json
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from apprentice.apprentice_class import Apprentice, RunStatus
from apprentice.cli import cli


class TestRunExitCodes(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(directory))
        Path("apprentice.yaml").write_text(
            """\
provider: {api_base_url: "https://remote.invalid", api_key: dummy, model: test}
local_model: {endpoint: "http://local.invalid", model_name: test}
tasks:
  - task_name: sort
    prompt_template: "Sort {items}"
    input_schema: [{name: items, type: string}]
    output_schema: [{name: content, type: string}]
    evaluators: [{type: exact_match, match_fields: [{name: content}]}]
    thresholds: {local_ready: 0.7, local_only: 0.9}
budget:
  max_daily_cost_usd: 1.0
  max_monthly_cost_usd: 10.0
  cost_per_input_token: 0.00001
  cost_per_output_token: 0.00002
finetuning: {backend: local_lora, model_base: test}
audit: {}
training_data: {}
""",
            encoding="utf-8",
        )

        # Keep the real config loader and task lookup, isolating clients and process state.
        self.enterContext(patch("apprentice.factory.os", environ={}))
        self.enterContext(patch("apprentice.audit_log.JsonLinesAuditLogger", autospec=True))
        self.enterContext(patch("apprentice.remote_api_client.create_remote_client"))
        self.enterContext(patch("apprentice.local_model_server.OllamaClient"))
        self.enterContext(patch("apprentice.config_loader._UNRESOLVED_VARS", []))
        self.enterContext(patch.object(cli, "signal"))
        self.enterContext(patch.object(cli, "configure_logging"))
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))

    def test_unknown_task_json(self):
        code = cli.main(["--json", "run", "missing", "--input", "{}"])

        self.assertEqual(code, 1, self.stderr.getvalue())
        result = json.loads(self.stdout.getvalue())
        self.assertIs(result["success"], False)
        self.assertEqual(result["task_name"], "missing")
        self.assertEqual(result["output"], {})
        self.assertEqual(result["error_message"], "Task 'missing' not found. Available tasks: ['sort']")

    def test_unknown_task_human(self):
        code = cli.main(["run", "missing", "--input", "{}"])

        self.assertEqual(code, 1, self.stderr.getvalue())
        output = self.stdout.getvalue()
        self.assertIn("Task: missing", output)
        self.assertIn("Success: False", output)
        self.assertIn("Error: Task 'missing' not found", output)

    def test_success_preserves_output(self):
        response = SimpleNamespace(status=RunStatus.success, output={"content": "a b"})
        with patch.object(Apprentice, "run", return_value=response):
            code = cli.main(["--json", "run", "sort", "--input", '{"items": "b a"}'])

        self.assertEqual(code, 0, self.stderr.getvalue())
        result = json.loads(self.stdout.getvalue())
        self.assertIs(result["success"], True)
        self.assertEqual(result["output"], {"content": "a b"})

    def test_report_without_a_run_result_still_exits_zero(self):
        code = cli.main(["--json", "report"])

        self.assertEqual(code, 0, self.stderr.getvalue())
        self.assertEqual(json.loads(self.stdout.getvalue())["tasks"][0]["task_name"], "sort")

    def test_missing_task_name(self):
        self.assertEqual(cli.main(["run", "--input", "{}"]), 2)
        self.assertIn("task_name", self.stderr.getvalue())

    def test_missing_input(self):
        self.assertEqual(cli.main(["run", "sort"]), 2)
        self.assertIn("--input", self.stderr.getvalue())
