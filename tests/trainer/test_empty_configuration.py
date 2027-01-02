"""Reject blank trainer configuration before touching local or remote storage."""

import io
import os
import runpy
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch


class EmptyConfigurationTests(unittest.TestCase):
    def test_blank_required_variables(self):
        script = Path(__file__).resolve().parents[2] / "docker/trainer/train.py"
        env = {"GCS_BUCKET": "demo", "GCS_PREFIX": "runs", "RUN_ID": "r1"}
        for name in env:
            for value in ("", "  "):
                with self.subTest(name=name, value=value):
                    cloud = Mock()
                    with (
                        patch.dict(os.environ, {**env, name: value}, clear=True),
                        patch.dict(sys.modules, {"google": Mock(cloud=cloud), "google.cloud": cloud}),
                        patch.object(Path, "exists", return_value=True),
                        patch.object(Path, "mkdir") as mkdir,
                        patch("shutil.rmtree") as remove,
                        patch("time.sleep"),
                        patch("builtins.open", side_effect=AssertionError("unexpected file access")),
                        redirect_stderr(io.StringIO()) as stderr,
                        self.assertRaises(SystemExit) as error,
                    ):
                        runpy.run_path(str(script), run_name="__main__")
                    self.assertEqual(error.exception.code, 1)
                    self.assertIn(
                        f"[trainer] FATAL: Required environment variable {name} is not set",
                        stderr.getvalue().splitlines(),
                    )
                    cloud.storage.Client.assert_not_called()
                    remove.assert_not_called()
                    mkdir.assert_not_called()
