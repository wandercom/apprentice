"""Exercise the container entry point with completed and unusable trainer results."""

import json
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

    def check_invalid(self, loss, steps, metric):
        job = self.job
        job.train.return_value = SimpleNamespace(training_loss=loss, global_step=steps)
        # A missed guard would let both tools succeed and publish a nonempty model.
        job.run_tool.return_value = Mock(returncode=0)
        with patch.object(Path, "stat", return_value=Mock(st_size=1024)), patch.object(Path, "unlink"):
            stdout, stderr, error, _, _, remove = job.run_trainer(expect_exit=True)

        job.train.assert_called_once_with()
        self.assertEqual(error.exception.code, 3)
        self.assertIn("[trainer] FATAL:", stderr.getvalue())
        self.assertIn(metric, stderr.getvalue())
        self.assertEqual(remove.call_args_list, [call("/tmp/training")] * 2)
        model = job.trl.SFTTrainer.call_args.kwargs["model"]
        model.save_pretrained_merged.assert_not_called()
        job.run_tool.assert_not_called()
        job.bucket.blob.return_value.upload_from_filename.assert_not_called()
        self.assertNotIn("Training complete", stdout.getvalue())
        self.assertNotIn("[trainer] Done", stdout.getvalue())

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
