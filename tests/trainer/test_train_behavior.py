"""Offline behavior tests for the container trainer."""

import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from itertools import chain, repeat
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock, call, patch

# The installed Docker SDK can shadow the repository's docker directory.
script = Path(__file__).resolve().parents[2] / "docker/trainer/train.py"
spec = importlib.util.spec_from_file_location("offline_trainer", script)
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


class RetryTests(unittest.TestCase):
    @patch.object(train, "time")
    def test_exhausts_custom_retry_limit(self, clock):
        last = OSError("second")
        operation = Mock(side_effect=[OSError(), last])
        with self.assertRaises(OSError) as error:
            train._retry(operation, retries=2)
        self.assertIs(error.exception, last)
        self.assertEqual(operation.call_count, 2)
        clock.sleep.assert_called_once_with(2)

    @patch.object(train, "time")
    def test_returns_successful_result(self, clock):
        result = object()
        operation = Mock(side_effect=[OSError(), OSError(), result])
        self.assertIs(train._retry(operation), result)
        self.assertEqual(operation.call_count, 3)
        self.assertEqual(clock.sleep.call_args_list, [call(2), call(4)])

    @patch.object(train, "time")
    def test_raises_last_exception_without_another_sleep(self, clock):
        last = OSError("last")
        operation = Mock(side_effect=[OSError(), OSError(), last])
        with self.assertRaises(OSError) as error:
            train._retry(operation)
        self.assertIs(error.exception, last)
        self.assertEqual(operation.call_count, 3)
        self.assertEqual(clock.sleep.call_args_list, [call(2), call(4)])


class TrainerTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.work = root / "training"
        self.work.mkdir()
        (self.work / "stale").touch()
        self.convert, self.quantize = root / "convert.py", root / "quantize"
        for tool in (self.convert, self.quantize):
            tool.touch()
        self.env = {"GCS_BUCKET": "test-bucket", "GCS_PREFIX": "runs", "RUN_ID": "r2",
            "BASE_MODEL": "tiny", "QUANTIZATION_TYPE": "Q8_0", "LLAMA_CPP_PATH": str(self.quantize)}
        paths = {"/tmp/training": self.work, str(self.quantize): self.quantize,
                 "/opt/llama.cpp/convert_hf_to_gguf.py": self.convert}
        self.enterContext(patch.object(train, "Path", side_effect=paths.__getitem__))
        self.enterContext(patch.object(train, "os", SimpleNamespace(environ=self.env)))
        clock = self.clock = self.enterContext(patch.object(train, "time", now=100))
        clock.monotonic.side_effect = lambda: clock.now + sum(c.args[0] for c in clock.sleep.call_args_list)
        self.run_tool = self.enterContext(patch.object(train.subprocess, "run", side_effect=self.convert_model))
        self.failed_tool, self.quantized = None, b"quantized model"
        self.data = ('{"messages":[{"role":"user","content":"red"}]}\n  \n'
                     '{"messages":[{"role":"user","content":"blue"}]}\n')
        self.client, self.uploads, self.download = Mock(), {}, Mock(wraps=self.write_data)
        self.model_upload, self.metrics_upload = Mock(wraps=self.save_model), Mock(wraps=self.save_metrics)
        self.client.return_value.bucket.return_value.blob.side_effect = {
            "runs/r2/data.jsonl": SimpleNamespace(download_to_filename=self.download),
            "runs/r2/model.gguf": SimpleNamespace(upload_from_filename=self.model_upload),
            "runs/r2/metrics.json": SimpleNamespace(upload_from_filename=self.metrics_upload),
        }.__getitem__
        self.model, self.dataset, self.trainer = Mock(), Mock(), Mock()
        self.model.from_pretrained.return_value = (Mock(), Mock())
        self.model.get_peft_model.return_value.save_pretrained_merged.side_effect = self.save_merged
        self.trainer.return_value.train.return_value = SimpleNamespace(training_loss=0.25, global_step=7)
        cloud = SimpleNamespace(storage=SimpleNamespace(Client=self.client))
        self.enterContext(patch.dict(sys.modules, {
            "google": SimpleNamespace(cloud=cloud), "google.cloud": cloud,
            "unsloth": SimpleNamespace(FastLanguageModel=self.model),
            "datasets": SimpleNamespace(Dataset=self.dataset), "trl": SimpleNamespace(SFTTrainer=self.trainer),
            "transformers": SimpleNamespace(TrainingArguments=Mock()),
        }))

    def write_data(self, filename):
        self.assertFalse((self.work / "stale").exists())
        Path(filename).write_text(self.data)

    def save_merged(self, directory, tokenizer, save_method):
        self.assertEqual(save_method, "merged_16bit")
        (Path(directory) / "weights").write_bytes(b"merged model")

    def convert_model(self, args, **kwargs):
        if args[0] == "python":
            self.assertEqual(args[1:3], [str(self.convert), str(self.work / "merged")])
            self.assertEqual((Path(args[2]) / "weights").read_bytes(), b"merged model")
            self.assertEqual(args[-2:], ["--outtype", "f16"])
            output = Path(args[args.index("--outfile") + 1])
            tool, content = "convert", b"intermediate"
        else:
            self.assertEqual(args[0], str(self.quantize))
            self.assertEqual(Path(args[1]).read_bytes(), b"intermediate")
            self.assertEqual(args[3], "Q8_0")
            output = Path(args[2])
            tool, content = "quantize", self.quantized
            self.clock.now += 12
        if tool == self.failed_tool:
            stderr = "tool error" if kwargs.get("capture_output") else None
            return SimpleNamespace(returncode=self.failure_status, stderr=stderr)
        if content is not None:
            output.write_bytes(content)
        return SimpleNamespace(returncode=0)

    def save_model(self, filename):
        self.assertFalse((self.work / "model-f16.gguf").exists())
        self.assertFalse((self.work / "merged").exists())
        self.clock.now += 30
        self.uploads["model"] = Path(filename).read_bytes()

    def save_metrics(self, filename):
        self.clock.now += 30
        self.uploads["metrics"] = json.loads(Path(filename).read_text())

    def assert_no_uploads(self):
        self.model_upload.assert_not_called()
        self.metrics_upload.assert_not_called()

    def assert_exit(self, code, message):
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as error:
            train.main()
        self.assertEqual(error.exception.code, code)
        self.assertIn(message, stderr.getvalue())
        self.assert_no_uploads()

    def test_locked_stale_file_aborts_startup(self):
        self.data = self.data.splitlines()[0]
        with patch.object(train.shutil, "rmtree", wraps=train.shutil.rmtree) as remove:
            remove.side_effect = [PermissionError("stale file locked"), DEFAULT, DEFAULT]
            self.assert_exit(1, "stale file locked")
        self.download.assert_not_called()
        self.trainer.assert_not_called()

    def test_cleanup_output_failure_allows_training(self):
        self.data, stdout = self.data.splitlines()[0], Mock(wraps=io.StringIO())
        stdout.write.side_effect = chain([BlockingIOError("blocked")], repeat(DEFAULT))
        with redirect_stdout(stdout), redirect_stderr(io.StringIO()) as stderr:
            train.main(exit_on_error=True)
        self.assertIn(f"Warning: cleanup of {self.work} failed: blocked", stderr.getvalue())
        self.assertEqual(set(self.uploads), {"model", "metrics"})

    def test_missing_configuration(self):
        for name in ("GCS_BUCKET", "GCS_PREFIX", "RUN_ID"):
            with self.subTest(name=name), patch.dict(self.env):
                del self.env[name]
                self.assert_exit(1, name)
                self.client.assert_not_called()

    def test_missing_converter(self):
        self.convert.unlink()
        self.assert_exit(4, "Convert script")
        self.client.assert_not_called()

    def test_missing_quantizer(self):
        self.quantize.unlink()
        self.assert_exit(4, "llama-quantize")
        self.client.assert_not_called()

    def check_empty_data(self, data):
        self.data = data
        self.assert_exit(2, "empty")
        self.model.from_pretrained.assert_not_called()
        self.assertFalse(self.work.exists())

    def test_empty_data(self):
        self.check_empty_data("")

    def test_whitespace_only(self):
        self.check_empty_data(" \n\t\n")

    def check_tool_failure(self, tool, status, calls):
        self.failed_tool, self.failure_status = tool, status
        self.assert_exit(4, "tool error")
        self.assertEqual(self.run_tool.call_count, calls)
        self.assertFalse(self.work.exists())

    def test_conversion_failure(self):
        self.check_tool_failure("convert", 9, 1)

    def test_conversion_status_one(self):
        self.check_tool_failure("convert", 1, 1)

    def test_quantization_failure(self):
        self.check_tool_failure("quantize", 9, 2)

    def test_quantization_status_one(self):
        self.check_tool_failure("quantize", 1, 2)

    def test_incomplete_quantization_then_retry(self):
        self.data = self.data.splitlines()[0]
        for self.quantized in (b"", None):
            with self.subTest(output=self.quantized), redirect_stdout(io.StringIO()) as stdout:
                self.assert_exit(4, "model.gguf")
                self.assertNotIn("Done", stdout.getvalue())
        self.quantized = b"model"
        train.main()
        self.assertEqual(self.uploads["model"], b"model")
        self.assertEqual(self.uploads["metrics"]["additional_metrics"]["gguf_size_bytes"], 5)

    def test_duration_survives_wall_clock_adjustments(self):
        for end in (1700, 5660):
            with self.subTest(wall_end=end):
                self.clock.time.side_effect = [2000, end]
                self.clock.monotonic.side_effect = [10, 70, 130]
                self.assert_total_duration(120)
                self.assertEqual(self.uploads.pop("metrics")["training_duration_seconds"], 60)

    def assert_total_duration(self, seconds):
        with redirect_stdout(io.StringIO()) as stdout:
            train.main()
        self.assertIn(f"[trainer] Total duration: {seconds}s", stdout.getvalue().splitlines())

    def test_success(self):
        self.assert_total_duration(72)
        self.client.return_value.bucket.assert_called_once_with("test-bucket")
        self.download.assert_called_once_with(str(self.work / "data.jsonl"))
        examples = [json.loads(line) for line in self.data.splitlines() if line.strip()]
        self.dataset.from_list.assert_called_once_with(examples)
        self.trainer.return_value.train.assert_called_once_with()
        self.assertEqual(self.run_tool.call_count, 2)
        self.model_upload.assert_called_once_with(str(self.work / "model.gguf"))
        self.metrics_upload.assert_called_once_with(str(self.work / "metrics.json"))
        self.assertEqual(self.uploads["model"], b"quantized model")
        self.assertEqual(self.uploads["metrics"], {
            "final_loss": 0.25, "num_steps": 7, "num_epochs_completed": 3.0,
            "training_duration_seconds": 12,
            "additional_metrics": {"gguf_size_bytes": len(b"quantized model"),
                "quantization_type": "Q8_0", "lora_rank": 16, "learning_rate": 0.0002,
                "num_examples": 2, "base_model": "tiny"},
        })
        self.clock.sleep.assert_not_called()
        self.assertFalse(self.work.exists())

    def test_metrics_count_single_record_without_trailing_newline(self):
        self.data = '{"messages":[{"role":"user","content":"green"}]}'
        train.main()
        self.assertEqual(self.uploads["metrics"]["additional_metrics"]["num_examples"], 1)
        self.assertFalse(self.work.exists())

    def test_transient_storage_errors(self):
        for operation in (self.client, self.download, self.model_upload, self.metrics_upload):
            operation.side_effect = [OSError("transient"), DEFAULT]
        self.assert_total_duration(94)
        self.assertEqual(self.clock.sleep.call_args_list, [call(2), call(5), call(10), call(5)])
        self.assertEqual(self.uploads["model"], b"quantized model")
        self.assertEqual(self.uploads["metrics"]["additional_metrics"]["num_examples"], 2)
        self.assertFalse(self.work.exists())

    def check_storage_failure(self, operation, delay):
        last = OSError("storage unavailable")
        operation.side_effect = [OSError(), OSError(), last]
        with self.assertRaises(OSError) as error:
            train.main()
        self.assertIs(error.exception, last)
        self.assertEqual(operation.call_count, 3)
        self.assertEqual(self.clock.sleep.call_args_list, [call(delay), call(delay * 2)])
        self.assertFalse(self.work.exists())

    def test_client_failure(self):
        self.check_storage_failure(self.client, 2)
        self.download.assert_not_called()
        self.assert_no_uploads()

    def test_download_failure(self):
        self.check_storage_failure(self.download, 5)
        self.model.from_pretrained.assert_not_called()
        self.assert_no_uploads()

    def test_model_upload_failure(self):
        self.check_storage_failure(self.model_upload, 10)
        self.metrics_upload.assert_not_called()

    def test_metrics_upload_failure(self):
        self.check_storage_failure(self.metrics_upload, 5)
        self.assertEqual(self.uploads, {"model": b"quantized model"})

    def test_training_failure(self):
        self.trainer.return_value.train.side_effect = RuntimeError("training failed")
        with self.assertRaisesRegex(RuntimeError, "training failed"):
            train.main()
        self.run_tool.assert_not_called()
        self.assert_no_uploads()
        self.assertFalse(self.work.exists())
