"""Exercise the container entry point with completed and unusable trainer results."""

import json
import os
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

    def run_invalid(self, loss, steps, *, stderr=None, remove_effect=None):
        job = self.job
        job.train.return_value = SimpleNamespace(training_loss=loss, global_step=steps)
        # A missed guard would let both tools succeed and publish a nonempty model.
        job.run_tool.return_value = Mock(returncode=0)
        with patch.object(Path, "stat", return_value=Mock(st_size=1024)), patch.object(Path, "unlink"):
            stdout, stderr, error, _, _, remove = job.run_trainer(
                expect_exit=True, stderr=stderr, remove_effect=remove_effect
            )

        job.train.assert_called_once_with()
        self.assertEqual(remove.call_args_list, [call("/tmp/training")] * 2)
        model = job.trl.SFTTrainer.call_args.kwargs["model"]
        model.save_pretrained_merged.assert_not_called()
        job.run_tool.assert_not_called()
        job.bucket.blob.return_value.upload_from_filename.assert_not_called()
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

    def check_stderr_pipe(self, mode):
        # Only a real interpreter shutdown catches a failed final flush (exit 120).
        child = "from tests.trainer.test_invalid_training_result import _run_with_pipe\n_run_with_pipe()"
        for loss, steps, metric in (("0.25", "0", "global_step"), ("nan", "7", "training_loss")):
            with self.subTest(loss=loss, steps=steps):
                result = subprocess.run(
                    [sys.executable, "-B", "-c", child, mode, loss, steps],
                    cwd=self.job.script.parents[2], capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(result.returncode, 3, result.stderr)
                if mode == "healthy":
                    self.assertIn("[trainer] FATAL:", result.stderr)
                    self.assertIn(metric, result.stderr)

    def test_healthy_stderr_pipe(self):
        self.check_stderr_pipe("healthy")

    def test_full_stderr_pipe(self):
        self.check_stderr_pipe("full")

    def test_disconnected_stderr_pipe(self):
        self.check_stderr_pipe("disconnected")

    def test_disconnected_stderr_during_cleanup_failure(self):
        self.check_stderr_pipe("disconnected-cleanup-failure")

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


def _run_with_pipe():
    mode, loss, steps = sys.argv[1:]
    case = TrainingResultTests()
    case.setUp()
    if mode != "healthy":
        reader, writer = os.pipe()
        os.dup2(writer, 2)
        os.close(writer)
        if mode == "full":
            os.set_blocking(2, False)
            with case.assertRaises(BlockingIOError):
                while True:
                    os.write(2, b"x" * 4096)
        else:
            os.close(reader)

    def cleanup(path):
        if not case.job.train.called:
            return
        # The log reader catches up only when the final cleanup starts.
        if mode == "full":
            os.read(reader, 4096)
        elif mode == "disconnected-cleanup-failure":
            raise PermissionError("cleanup denied")

    code, _ = case.run_invalid(float(loss), int(steps), stderr=sys.stderr, remove_effect=cleanup)
    sys.exit(code)
