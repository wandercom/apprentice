"""Exercise the container entry point with completed and unusable trainer results."""

import json
import os
import runpy
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, mock_open, patch

from tests.trainer import test_failure_exit_codes


class TrainingResultTests(unittest.TestCase):
    def setUp(self):
        self.job = test_failure_exit_codes.FailureExitTests()
        self.job.setUp()
        example = (
            '{"messages":[{"role":"user","content":"What is two plus two?"},'
            '{"role":"assistant","content":"Four."}]}\n'
        )
        self.job.open = mock_open(read_data=example)

    def test_component_traceability(self):
        module = runpy.run_path(str(self.job.script))
        self.assertEqual(module.get("_PACT_KEY"), "PACT:docker_trainer_train")

    def run_with_result(self, loss, steps, **kwargs):
        job = self.job
        job.train.return_value = SimpleNamespace(training_loss=loss, global_step=steps)
        # A missed guard would let both tools succeed and publish a nonempty model.
        job.run_tool.return_value = Mock(returncode=0)
        with patch.object(Path, "stat", return_value=Mock(st_size=1024)), patch.object(Path, "unlink"):
            return job.run_trainer(**kwargs)

    def assert_stopped(self, remove):
        job = self.job
        job.train.assert_called_once_with()
        self.assertEqual(remove.call_args_list, [call("/tmp/training")] * 2)
        model = job.trl.SFTTrainer.call_args.kwargs["model"]
        model.save_pretrained_merged.assert_not_called()
        job.run_tool.assert_not_called()
        job.bucket.blob.return_value.upload_from_filename.assert_not_called()

    def run_invalid(self, loss, steps, *, stderr=None, remove_effect=None):
        stdout, stderr, error, _, _, remove = self.run_with_result(
            loss, steps, expect_exit=True, stderr=stderr, remove_effect=remove_effect
        )
        self.assert_stopped(remove)
        self.assertNotIn("Training complete", stdout.getvalue())
        self.assertNotIn("[trainer] Done", stdout.getvalue())
        return error.exception.code, stderr

    def check_invalid(self, loss, steps, metric):
        code, stderr = self.run_invalid(loss, steps)
        self.assertEqual(code, 3)
        self.assertIn("[trainer] FATAL:", stderr.getvalue())
        self.assertIn(metric, stderr.getvalue())

    def test_nan_loss(self):
        self.check_invalid(float("nan"), 7, "training_loss")

    def test_positive_infinite_loss(self):
        self.check_invalid(float("inf"), 7, "training_loss")

    def test_negative_infinite_loss(self):
        self.check_invalid(float("-inf"), 7, "training_loss")

    def test_zero_steps(self):
        self.check_invalid(0.25, 0, "global_step")

    def test_negative_steps(self):
        self.check_invalid(0.25, -1, "global_step")

    def check_direct_failure(self, loss, steps, metric):
        remove = Mock()
        with self.assertRaisesRegex(ValueError, metric):
            self.run_with_result(loss, steps, direct=True, remove_effect=remove)
        self.assert_stopped(remove)

    def test_direct_main_raises_for_nonfinite_loss(self):
        self.check_direct_failure(float("nan"), 7, "training_loss")

    def test_direct_main_raises_for_zero_steps(self):
        self.check_direct_failure(0.25, 0, "global_step")

    def check_pipe(self, mode):
        # Only a real interpreter shutdown catches a failed final flush (exit 120).
        child = "from tests.trainer.test_invalid_training_result import _run_with_pipe\n_run_with_pipe()"
        for loss, steps, metric in (("0.25", "0", "global_step"), ("nan", "7", "training_loss")):
            with self.subTest(loss=loss, steps=steps):
                result = subprocess.run(
                    [sys.executable, "-B", "-c", child, mode, loss, steps],
                    cwd=self.job.script.parents[2], capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(result.returncode, 3, result.stderr)
                if mode in ("healthy", "disconnected-stdout"):
                    self.assertIn("[trainer] FATAL:", result.stderr)
                    self.assertIn(metric, result.stderr)
                    self.assertNotIn("Exception ignored", result.stderr)

    def test_healthy_stderr_pipe(self):
        self.check_pipe("healthy")

    def test_full_stderr_pipe(self):
        self.check_pipe("full")

    def test_full_blocking_stderr_pipe(self):
        self.check_pipe("blocking-full")

    def test_full_blocking_stderr_during_cleanup_failure(self):
        self.check_pipe("blocking-full-cleanup-failure")

    def test_disconnected_stderr_pipe(self):
        self.check_pipe("disconnected")

    def test_disconnected_stderr_during_cleanup_failure(self):
        self.check_pipe("disconnected-cleanup-failure")

    def test_disconnected_stdout_during_cleanup(self):
        self.check_pipe("disconnected-stdout")

    def check_valid(self, loss, steps):
        job = self.job
        job.train.return_value = SimpleNamespace(training_loss=loss, global_step=steps)
        # The success helper verifies both uploads against separate blobs, cleanup and Done.
        job.check_cleanup()

        job.train.assert_called_once_with()
        self.assertEqual(job.run_tool.call_count, 2)
        metrics = json.loads("".join(c.args[0] for c in job.open.return_value.write.call_args_list))
        self.assertEqual(metrics["final_loss"], loss)
        self.assertEqual(metrics["num_steps"], steps)
        self.assertEqual(metrics["additional_metrics"]["num_examples"], 1)

    def test_finite_loss(self):
        self.check_valid(0.375, 9)

    def test_zero_loss(self):
        self.check_valid(0.0, 1)

    def test_loss_smaller_than_display_precision(self):
        self.check_valid(2**-20, 2)


def _run_with_pipe():
    mode, loss, steps = sys.argv[1:]
    case = TrainingResultTests()
    case.setUp()
    blocking_full = mode in ("blocking-full", "blocking-full-cleanup-failure")
    if mode != "healthy":
        reader, writer = os.pipe()
        if mode == "full" or blocking_full:
            # Fill safely before attaching stderr. Only the original "full" case drains at cleanup.
            os.set_blocking(writer, False)
            for chunk in (b"x" * 4096, b"x"):
                with case.assertRaises(BlockingIOError):
                    while True:
                        os.write(writer, chunk)
            os.set_blocking(writer, blocking_full)
        elif mode != "disconnected-stdout":
            os.close(reader)
        os.dup2(writer, 1 if mode == "disconnected-stdout" else 2)
        os.close(writer)
        if blocking_full:
            case.assertTrue(os.get_blocking(2))

    original_mode = os.get_blocking(2)
    final_cleanup = Mock()

    def cleanup(path):
        if not case.job.train.called:
            return
        final_cleanup(path)
        if mode == "disconnected-stdout":
            # Send only the final cleanup message to the child's buffered stdout.
            sys.stdout = sys.__stdout__
            os.close(reader)
        elif mode == "full":
            # The log reader catches up only when the final cleanup starts.
            os.read(reader, 4096)
        elif mode in ("disconnected-cleanup-failure", "blocking-full-cleanup-failure"):
            raise PermissionError("cleanup denied")

    code, _ = case.run_invalid(float(loss), int(steps), stderr=sys.stderr, remove_effect=cleanup)
    final_cleanup.assert_called_once_with("/tmp/training")
    case.assertEqual(os.get_blocking(2), original_mode)
    sys.exit(code)
