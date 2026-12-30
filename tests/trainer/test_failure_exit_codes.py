"""Exercise the trainer as the container entry point, entirely offline."""

import errno
import io
import os
import runpy
import sys
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from subprocess import run as run_child
from unittest.mock import Mock, call, mock_open, patch


class FailureExitTests(unittest.TestCase):
    def setUp(self):
        self.env = {"GCS_BUCKET": "demo", "GCS_PREFIX": "runs", "RUN_ID": "r1"}
        self.script = Path(__file__).resolve().parents[2] / "docker/trainer/train.py"
        self.run_tool = Mock(return_value=Mock(returncode=1, stderr="bad model"))
        self.cloud = Mock()
        self.bucket = self.cloud.storage.Client.return_value.bucket.return_value
        self.download = self.bucket.blob.return_value.download_to_file
        self.open = mock_open(read_data='{"messages":[]}\n')
        self.sleep = Mock()
        self.trl = Mock()
        self.train = self.trl.SFTTrainer.return_value.train
        self.train.return_value = Mock(training_loss=0.25, global_step=1)

    def run_trainer(
        self, *, expect_exit=False, exists_effect=None, remove_effect=None, stderr=None, direct=False
    ):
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
        stdout = io.StringIO()
        if stderr is None:
            stderr = io.StringIO()
        with (
            patch.dict(os.environ, self.env, clear=True),
            patch.dict(sys.modules, modules),
            patch.object(Path, "exists", return_value=True, side_effect=exists_effect) as exists,
            patch.object(Path, "mkdir") as mkdir,
            patch("shutil.rmtree", side_effect=remove_effect) as remove,
            patch("builtins.open", self.open),
            patch("time.sleep", self.sleep),
            patch("subprocess.run", self.run_tool),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) if expect_exit else nullcontext() as error,
        ):
            if direct:
                runpy.run_path(str(self.script))["main"]()
            else:
                runpy.run_path(str(self.script), run_name="__main__")

        return stdout, stderr, error, exists, mkdir, remove

    def check_failure(self, code, diagnostic, *, cleanup_stat_failed=False, exists_effect=None):
        stdout, stderr, error, exists, mkdir, remove = self.run_trainer(
            expect_exit=True, exists_effect=exists_effect
        )
        self.assertEqual(error.exception.code, code)
        self.assertIn(f"[trainer] FATAL: {diagnostic}", stderr.getvalue())
        self.assertEqual(stderr.getvalue().count("[trainer] FATAL:"), 1)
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
        self.assertEqual(self.sleep.call_args_list, [call(5), call(10)])
        self.train.assert_not_called()

    def test_download_destination_full(self):
        destination = "/tmp/training/data.jsonl"
        error = OSError(errno.ENOSPC, "No space left on device", destination)
        self.download.side_effect = error
        self.check_failure(1, f"OSError: {error}")
        self.open.assert_called_once_with(destination, "wb")
        self.download.assert_called_once()
        self.sleep.assert_not_called()
        self.train.assert_not_called()

    def check_buffered_destination_full(self, payload, *, on_close):
        destination = "/tmp/training/data.jsonl"
        raw = io.BytesIO()
        failure = OSError(errno.ENOSPC, "No space left on device")
        raw.write = Mock(side_effect=failure)
        stream = io.BufferedWriter(raw, buffer_size=8)
        self.open.return_value = stream
        completed = Mock()

        def download(output):
            output.write(payload)
            completed()

        self.download.side_effect = download
        expected = OSError(errno.ENOSPC, failure.strerror, destination)
        self.check_failure(1, f"OSError: {expected}")
        self.open.assert_called_once_with(destination, "wb")
        self.download.assert_called_once()
        self.assertEqual(completed.called, on_close)
        raw.write.assert_called_once()
        self.assertTrue(stream.closed)
        self.sleep.assert_not_called()
        self.train.assert_not_called()

    def test_destination_full_during_write(self):
        self.check_buffered_destination_full(b'{"messages":[]}\n', on_close=False)

    def test_destination_full_during_buffered_close(self):
        self.check_buffered_destination_full(b"{}\n", on_close=True)

    def test_download_disk_full_without_confirmed_destination(self):
        for filename in (None, "/tmp/other.jsonl"):
            with self.subTest(filename=filename):
                self.download.reset_mock()
                self.sleep.reset_mock()
                error = OSError(errno.ENOSPC, "No space left on device", filename)
                self.download.side_effect = error
                self.check_failure(2, f"OSError: {error}")
                self.assertEqual(self.download.call_count, 3)
                self.assertEqual(self.sleep.call_args_list, [call(5), call(10)])

    def test_trainer_initialization_failure(self):
        self.trl.SFTTrainer.side_effect = RuntimeError("out of memory")
        self.check_failure(3, "RuntimeError: out of memory")
        self.trl.SFTTrainer.assert_called_once()
        self.train.assert_not_called()
        self.run_tool.assert_not_called()

    def test_direct_main_propagates_trainer_initialization_failure(self):
        failure = RuntimeError("out of memory")
        self.trl.SFTTrainer.side_effect = failure
        with self.assertRaises(RuntimeError) as error:
            self.run_trainer(direct=True)
        self.assertIs(error.exception, failure)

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

    def fail_with_invalid_stderr(self, command, **kwargs):
        if command[0] == "python" and self.quantizer_fails:
            return Mock(returncode=0)
        child = r"import os, sys; os.write(2, b'bad \xff model'); sys.exit(7)"
        return run_child([sys.executable, "-c", child], **kwargs)

    def test_converter_invalid_stderr(self):
        self.quantizer_fails = False
        self.run_tool.side_effect = self.fail_with_invalid_stderr
        self.check_failure(4, "HF-to-GGUF conversion failed:\nbad \ufffd model")

    def test_quantizer_invalid_stderr(self):
        self.quantizer_fails = True
        self.run_tool.side_effect = self.fail_with_invalid_stderr
        self.check_failure(4, "Quantization failed:\nbad \ufffd model")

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

    def check_cleanup(self, *, unlink_error=None, merged_error=None, stderr=None):
        model, metrics = Mock(), Mock()
        self.bucket.blob.side_effect = {
            "runs/r1/data.jsonl": self.bucket.blob.return_value,
            "runs/r1/model.gguf": model,
            "runs/r1/metrics.json": metrics,
        }.__getitem__
        self.run_tool.return_value = Mock(returncode=0)
        work = Path("/tmp/training")
        with (
            patch.object(Path, "stat", return_value=Mock(st_size=1024)),
            patch.object(Path, "unlink", autospec=True, side_effect=unlink_error) as unlink,
        ):
            stdout, stderr, _, _, _, remove = self.run_trainer(
                remove_effect=[None, merged_error, None], stderr=stderr
            )
        unlink.assert_called_once_with(work / "model-f16.gguf")
        self.assertEqual(remove.call_args_list, [call(str(p)) for p in (work, work / "merged", work)])
        self.assertIn("[trainer] Done", stdout.getvalue())
        model.upload_from_filename.assert_called_once_with(str(work / "model.gguf"))
        metrics.upload_from_filename.assert_called_once_with(str(work / "metrics.json"))
        self.bucket.blob.return_value.upload_from_filename.assert_not_called()
        return stderr.getvalue()

    def test_unlink_denied_preserves_uploads(self):
        error = PermissionError(13, "denied")
        stderr = self.check_cleanup(unlink_error=error)
        self.assertIn(f"Warning: cleanup of /tmp/training/model-f16.gguf failed: {error}", stderr)

    def test_disappearing_intermediate_preserves_uploads(self):
        stderr = self.check_cleanup(unlink_error=FileNotFoundError("gone"))
        self.assertNotIn("Warning: cleanup", stderr)

    def test_broken_warning_stream_preserves_uploads(self):
        stderr = io.StringIO()
        error = PermissionError(13, "denied")
        with patch.object(stderr, "write", side_effect=BrokenPipeError("closed")) as write:
            self.check_cleanup(unlink_error=error, merged_error=error, stderr=stderr)
        self.assertEqual(write.call_count, 2)

    def test_merged_cleanup_denied_preserves_uploads(self):
        error = PermissionError(13, "denied")
        stderr = self.check_cleanup(merged_error=error)
        self.assertIn(f"Warning: cleanup of /tmp/training/merged failed: {error}", stderr)

    def test_missing_final_model(self):
        self.run_tool.return_value = Mock(returncode=0)
        with patch.object(Path, "stat", side_effect=FileNotFoundError("missing model.gguf")):
            self.check_failure(4, "FileNotFoundError: missing model.gguf")

    def test_empty_final_model(self):
        self.run_tool.return_value = Mock(returncode=0)
        with patch.object(Path, "stat", return_value=Mock(st_size=0)):
            self.check_failure(4, "ValueError: Quantizer produced an empty model.gguf")
