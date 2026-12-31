"""QLoRA trainer for KubernetesLoRABackend. Exit codes: 1 general, 2 GCS, 3 training, 4 conversion."""

import errno
import json
import math
import os
import shutil
import subprocess
import sys
import time
from contextlib import closing, contextmanager, nullcontext, suppress
from functools import partial
from io import FileIO
from pathlib import Path

_PACT_KEY = "PACT:docker_trainer_train"
EXIT_GCS_ERROR = 2
EXIT_TRAINING_ERROR = 3
EXIT_CONVERSION_ERROR = 4


def _download(blob, destination):
    if not hasattr(blob, "download_to_file"):
        return blob.download_to_filename(destination)

    # Only local file operations can supply a missing filename, never the SDK call.
    def local_io(fn, *args):
        try:
            return fn(*args)
        except OSError as error:
            if error.errno == errno.ENOSPC and error.filename is None:
                error.filename = destination
            raise

    class Destination:
        def __getattr__(self, name):
            method = getattr(stream, name)
            return partial(local_io, method) if name in ("write", "flush", "close") else method

    stream = local_io(open, destination, "wb")
    with closing(Destination()) as output:
        blob.download_to_file(output)


def _retry(fn, retries=3, base_delay=2.0, operation="operation", *, destination=None, exit_on_error=False):
    """Retry a callable with exponential backoff. Returns the result or re-raises."""
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as e:
            if destination and isinstance(e, OSError) and e.errno == errno.ENOSPC and e.filename == destination:
                if exit_on_error:
                    _fatal(e, 1)
                raise
            if attempt == retries:
                print(f"[trainer] {operation} failed after {retries} attempts: {e}", file=sys.stderr)
                raise
            delay = base_delay * (2 ** (attempt - 1))
            message = f"[trainer] {operation} failed (attempt {attempt}/{retries}): {e}."
            print(f"{message} Retrying in {delay:.1f}s...", file=sys.stderr)
            time.sleep(delay)


@contextmanager
def _nonblocking(stream):
    """A stalled log reader must not hold up failure reporting or the final flush."""
    try:
        fd = stream.fileno()
    except (AttributeError, OSError):  # In-memory streams have no descriptor.
        yield
        return
    blocking = os.get_blocking(fd)
    os.set_blocking(fd, False)
    try:
        yield
    finally:
        os.set_blocking(fd, blocking)


def _warn_cleanup(path: Path, error: Exception) -> None:
    if not isinstance(error, FileNotFoundError):
        with suppress(Exception), _nonblocking(sys.stderr):
            print(f"[trainer] Warning: cleanup of {path} failed: {error}", file=sys.stderr)


def _cleanup_work_dir(work_dir: Path, *, required: bool = False) -> None:
    try:
        if work_dir.exists():
            shutil.rmtree(str(work_dir))
            required = False  # Reporting success is best effort even at startup.
            with _nonblocking(sys.stdout) if sys.exc_info()[0] else nullcontext():
                print(f"[trainer] Cleaned up {work_dir}")
    except Exception as e:
        if required:
            _fatal(e, 1)
        _warn_cleanup(work_dir, e)


class _PendingDiagnostic(SystemExit):
    """The log pipe was full. Retry the diagnostic once after cleanup."""


def _fatal(error: Exception, code: int) -> None:
    with suppress(Exception), _nonblocking(sys.stderr):
        message = f"[trainer] FATAL: {type(error).__name__}: {error}\n"
        raw = getattr(sys.stderr, "buffer", None)
        if isinstance(raw, FileIO):
            # Under -u, the text wrapper silently discards a would-block result.
            if raw.write(message.encode(sys.stderr.encoding, sys.stderr.errors)) is None:
                raise _PendingDiagnostic(code) from error
        else:
            sys.stderr.write(message)
    sys.exit(code)


def main(*, exit_on_error: bool = False) -> None:
    def run_operation(code, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as error:
            if exit_on_error:
                _fatal(error, code)
            raise

    retry_storage = partial(run_operation, EXIT_GCS_ERROR, _retry)

    for var in ("GCS_BUCKET", "GCS_PREFIX", "RUN_ID"):
        if not os.environ.get(var, "").strip():
            print(f"[trainer] FATAL: Required environment variable {var} is not set", file=sys.stderr)
            sys.exit(1)

    gcs_bucket = os.environ["GCS_BUCKET"]
    gcs_prefix = os.environ["GCS_PREFIX"]
    run_id = os.environ["RUN_ID"]
    base_model = os.environ.get("BASE_MODEL", "unsloth/llama-3.1-8b-bnb-4bit")
    quantization_type = os.environ.get("QUANTIZATION_TYPE", "Q4_K_M")
    max_seq_length = int(os.environ.get("MAX_SEQ_LENGTH", "2048"))
    lora_rank = int(os.environ.get("LORA_RANK", "16"))
    learning_rate = float(os.environ.get("LEARNING_RATE", "2e-4"))
    num_epochs = int(os.environ.get("NUM_EPOCHS", "3"))

    work_dir = Path("/tmp/training")
    _cleanup_work_dir(work_dir, required=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    data_path, merged_dir = work_dir / "data.jsonl", work_dir / "merged"
    gguf_path, metrics_path = work_dir / "model.gguf", work_dir / "metrics.json"

    print(f"[trainer] Starting run {run_id}")
    print(f"[trainer] Base model: {base_model}")
    print(f"[trainer] Quantization: {quantization_type}")
    print(f"[trainer] LoRA rank: {lora_rank}, LR: {learning_rate}, Epochs: {num_epochs}")

    convert_script = Path("/opt/llama.cpp/convert_hf_to_gguf.py")
    llama_quantize = os.environ.get("LLAMA_CPP_PATH", "/usr/local/bin/llama-quantize")
    for name, path in (("Convert script", convert_script), ("llama-quantize", Path(llama_quantize))):
        if not path.exists():
            print(f"[trainer] FATAL: {name} not found at {path}", file=sys.stderr)
            sys.exit(EXIT_CONVERSION_ERROR)

    train_start = time.monotonic()
    try:
        print("[trainer] Downloading training data from GCS...")
        from google.cloud import storage

        gcs_client = retry_storage(storage.Client, operation="GCS client init")
        bucket = gcs_client.bucket(gcs_bucket)
        gcs_data_blob = f"{gcs_prefix}/{run_id}/data.jsonl"
        blob = bucket.blob(gcs_data_blob)
        retry_storage(
            lambda: _download(blob, str(data_path)), destination=str(data_path), exit_on_error=exit_on_error,
            base_delay=5.0, operation=f"GCS download gs://{gcs_bucket}/{gcs_data_blob}",
        )

        with open(data_path) as f:
            examples = [json.loads(line) for line in map(str.strip, f) if line]
        if not examples:
            print("[trainer] FATAL: Training data file is empty", file=sys.stderr)
            sys.exit(EXIT_GCS_ERROR)

        print(f"[trainer] Loaded {len(examples)} training examples")
        print("[trainer] Loading model and tokenizer...")
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_model, max_seq_length=max_seq_length, load_in_4bit=True,
        )

        print("[trainer] Applying LoRA adapters...")
        model = FastLanguageModel.get_peft_model(
            model, r=lora_rank, lora_alpha=lora_rank * 2, lora_dropout=0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth",
        )

        from datasets import Dataset

        def format_chat(example: dict) -> dict:
            text = tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)
            return {"text": text}

        dataset = Dataset.from_list(examples).map(format_chat)

        print("[trainer] Starting training...")
        from trl import SFTTrainer
        from transformers import TrainingArguments

        training_args = TrainingArguments(
            output_dir=str(work_dir / "model"), per_device_train_batch_size=2, gradient_accumulation_steps=4,
            warmup_steps=5, num_train_epochs=num_epochs, learning_rate=learning_rate,
            fp16=True, logging_steps=10, save_strategy="no", optim="adamw_8bit",
        )

        def train():
            result = SFTTrainer(
                model=model, tokenizer=tokenizer, train_dataset=dataset, args=training_args,
                dataset_text_field="text", max_seq_length=max_seq_length, packing=False,
            ).train()
            if not math.isfinite(result.training_loss):
                raise ValueError(f"training_loss must be finite, got {result.training_loss}")
            if result.global_step <= 0:
                raise ValueError(f"global_step must be positive, got {result.global_step}")
            return result

        result = run_operation(EXIT_TRAINING_ERROR, train)
        print(f"[trainer] Training complete. Loss: {result.training_loss:.4f}, Steps: {result.global_step}")

        print("[trainer] Merging LoRA adapters...")
        merged_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")

        print(f"[trainer] Converting to GGUF ({quantization_type})...")
        f16_gguf = work_dir / "model-f16.gguf"
        try:
            for stage, command in (
                ("HF-to-GGUF conversion", ["python", str(convert_script), str(merged_dir),
                                           "--outfile", str(f16_gguf), "--outtype", "f16"]),
                ("Quantization", [llama_quantize, str(f16_gguf), str(gguf_path), quantization_type]),
            ):
                tool = subprocess.run(
                    command, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
                )
                if tool.returncode != 0:
                    print(f"[trainer] FATAL: {stage} failed:\n{tool.stderr}", file=sys.stderr)
                    sys.exit(EXIT_CONVERSION_ERROR)
            gguf_size = gguf_path.stat().st_size
        except OSError as error:
            _fatal(error, EXIT_CONVERSION_ERROR)
        if gguf_size == 0:
            _fatal(ValueError("Quantizer produced an empty model.gguf"), EXIT_CONVERSION_ERROR)
        print(f"[trainer] GGUF created: {gguf_size / 1024 / 1024:.1f} MB")

        try:
            f16_gguf.unlink()
        except OSError as error:
            _warn_cleanup(f16_gguf, error)
        _cleanup_work_dir(merged_dir)

        metrics = {
            "final_loss": result.training_loss,
            "num_steps": result.global_step,
            "num_epochs_completed": float(num_epochs),
            "training_duration_seconds": time.monotonic() - train_start,
            "additional_metrics": {
                "gguf_size_bytes": gguf_size, "quantization_type": quantization_type,
                "lora_rank": lora_rank, "learning_rate": learning_rate,
                "num_examples": len(examples), "base_model": base_model,
            },
        }
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        def upload(path, name, delay, detail=""):
            print(f"[trainer] Uploading {name} to GCS...")
            blob = bucket.blob(f"{gcs_prefix}/{run_id}/{path.name}")
            operation = f"GCS upload {name}{detail}"
            retry_storage(lambda: blob.upload_from_filename(str(path)), base_delay=delay, operation=operation)

        upload(gguf_path, "GGUF", 10.0, f" ({gguf_size / 1024 / 1024:.1f} MB)")
        upload(metrics_path, "metrics", 5.0)
        print(f"[trainer] Done. Artifacts at gs://{gcs_bucket}/{gcs_prefix}/{run_id}/")
        print(f"[trainer] Total duration: {time.monotonic() - train_start:.0f}s")
    finally:
        _cleanup_work_dir(work_dir)


if __name__ == "__main__":
    try:
        main(exit_on_error=True)
    except _PendingDiagnostic as pending:
        _fatal(pending.__cause__, pending.code)
    except Exception as e:
        _fatal(e, 1)
    finally:  # A failed flush at interpreter shutdown would replace the job's exit code with 120.
        for stream in (sys.stdout, sys.stderr):
            with suppress(Exception), _nonblocking(stream) if sys.exc_info()[0] else nullcontext():
                try:
                    stream.flush()
                except OSError:
                    stream.close()
