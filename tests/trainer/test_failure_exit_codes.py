"""Exercise the trainer as the container entry point, entirely offline."""

import io
import os
import runpy
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, call, mock_open, patch


class FailureExitTests(unittest.TestCase):
    def setUp(self):
        self.env = {"GCS_BUCKET": "demo", "GCS_PREFIX": "runs", "RUN_ID": "r1"}
        self.script = Path(__file__).resolve().parents[2] / "docker/trainer/train.py"
        self.run_tool = Mock(return_value=Mock(returncode=1, stderr="bad model"))
        self.cloud = Mock()
        self.bucket = self.cloud.storage.Client.return_value.bucket.return_value
        self.download = self.bucket.blob.return_value.download_to_filename
        self.trl = Mock()
        self.train = self.trl.SFTTrainer.return_value.train
        self.train.return_value = Mock(training_loss=0.25, global_step=1)

    def check_failure(self, code, diagnostic, *, cleanup_stat_failed=False, exists_effect=None):
        unsloth = Mock()
        unsloth.FastLanguageModel.from_pretrained.return_value = (Mock(), Mock())
        modules = {
            "google": Mock(cloud=self.cloud),
            "google.cloud": self.cloud,
            "unsloth": unsloth,
            "datasets": Mock(),
            "transformers": Mock(),
            "trl": self.trl,
        }
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, self.env, clear=True),
            patch.dict(sys.modules, modules),
            patch.object(Path, "exists", return_value=True, side_effect=exists_effect) as exists,
            patch.object(Path, "mkdir") as mkdir,
            patch("shutil.rmtree") as remove,
            patch("builtins.open", mock_open(read_data='{"messages":[]}\n')),
            patch("time.sleep"),
            patch("subprocess.run", self.run_tool),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as error,
        ):
            runpy.run_path(str(self.script), run_name="__main__")

        self.assertEqual(error.exception.code, code)
        self.assertIn(f"[trainer] FATAL: {diagnostic}", stderr.getvalue())
        self.assertNotIn("[trainer] Done", stdout.getvalue())
        self.bucket.blob.return_value.upload_from_filename.assert_not_called()
        if exists_effect is not None:
            exists.assert_called_once_with()
            mkdir.assert_not_called()
            remove.assert_not_called()
        elif cleanup_stat_failed:
            self.assertIn(
                "Warning: cleanup of /tmp/training failed: cleanup stat failed", stderr.getvalue()
            )
            self.assertEqual(stderr.getvalue().count("[trainer] FATAL:"), 1)
            remove.assert_called_once_with("/tmp/training")
        elif code != 1:
            # Startup removes stale files and finally removes this run's files.
            self.assertEqual(remove.call_args_list, [call("/tmp/training")] * 2)

    def test_startup_stat_failure_leaves_active_run_untouched(self):
        self.env["RUN_ID"] = "r2"
        self.download.side_effect = OSError("offline")
        self.check_failure(
            1, "OSError: stat failed", exists_effect=[OSError("stat failed"), True, True, True]
        )
        self.download.assert_not_called()

    def test_download_exhausted(self):
        self.download.side_effect = OSError("offline")
        self.check_failure(2, "OSError: offline")
        self.assertEqual(self.download.call_count, 3)
        self.train.assert_not_called()

    def test_training_interrupted(self):
        self.train.side_effect = RuntimeError("training interrupted")
        self.check_failure(3, "RuntimeError: training interrupted")
        self.train.assert_called_once_with()

    def test_cleanup_stat_preserves_download_failure(self):
        def fail_download(filename):
            Path.exists.side_effect = OSError("cleanup stat failed")
            raise OSError("offline")

        self.download.side_effect = fail_download
        self.check_failure(2, "OSError: offline", cleanup_stat_failed=True)
        self.assertEqual(self.download.call_count, 3)

    def test_cleanup_stat_preserves_training_failure(self):
        def fail_training():
            Path.exists.side_effect = OSError("cleanup stat failed")
            raise RuntimeError("training interrupted")

        self.train.side_effect = fail_training
        self.check_failure(3, "RuntimeError: training interrupted", cleanup_stat_failed=True)
        self.train.assert_called_once_with()

    def test_missing_configuration(self):
        del self.env["RUN_ID"]
        self.check_failure(1, "Required environment variable RUN_ID is not set")

    def test_conversion_failed(self):
        self.check_failure(4, "HF-to-GGUF conversion failed:\nbad model")

    def test_converted_output_stat_denied(self):
        self.run_tool.return_value = Mock(returncode=0)
        path = Path("/tmp/training/model.gguf")
        error = PermissionError(13, "Permission denied", str(path))
        with patch.object(Path, "stat", autospec=True, side_effect=error) as stat:
            self.check_failure(4, f"PermissionError: {error}")
        stat.assert_called_once_with(path)
        self.assertEqual(self.run_tool.call_count, 2)

    def test_quantizer_disappears_after_existence_check(self):
        quantizer = "/usr/local/bin/llama-quantize"
        error = FileNotFoundError(2, "No such file or directory", quantizer)
        self.run_tool.side_effect = [Mock(returncode=0), error]
        self.check_failure(4, f"FileNotFoundError: {error}")
        self.assertEqual(self.run_tool.call_args.args[0][0], quantizer)
