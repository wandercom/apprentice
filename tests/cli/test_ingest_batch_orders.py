"""Offline checks for per-import reports and cumulative JSONL storage."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from random import Random
from threading import Barrier
from types import SimpleNamespace

import pytest

from apprentice import config_loader
from apprentice.cli.cli import execute_ingest
from apprentice.cli.cli_models import IngestArgs
from apprentice.training_data_store import TrainingDataStore


@contextmanager
def require_overlapping_imports():
    barrier = Barrier(2, timeout=2)
    add_examples = TrainingDataStore.add_examples

    def synchronized_add(store, examples):
        barrier.wait()
        return add_examples(store, examples)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TrainingDataStore, "add_examples", synchronized_add)
        yield


@pytest.fixture
def ingest(monkeypatch):
    def local_config(path):
        return SimpleNamespace(training_data=SimpleNamespace(storage_dir=str(path.parent / "store")))

    monkeypatch.setattr(config_loader, "load_config", local_config)

    def run(directory, rows, truncated=False):
        directory.mkdir(exist_ok=True)
        source = directory / "batch.jsonl"
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        if truncated:
            data += '{"input": "unfinished'
        source.write_text(data, encoding="utf-8")
        return execute_ingest(IngestArgs(file_path=str(source)), str(directory / "config.yaml"))

    return run


def example(task, index):
    return {
        "task_type": task,
        "input": f"梨,\tapple, café-{index}",
        "output": f"apple, café-{index},\t梨",
        "timestamp": f"2025-01-01T00:00:{index % 60:02d}Z",
        "metadata": {"index": index, "labels": ["fruit", "水果"]},
    }


def check_store(directory, history):
    stored = {
        path.stem: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for path in (directory / "store").glob("*.jsonl")
    }
    expected = {}
    for row in history:
        expected.setdefault(row["task_type"], []).append(row)
    assert stored == expected


def check_report(result, rows):
    assert result["status"] == ("ok" if rows else "empty")
    assert result["count"] == len(rows)
    tasks = result.get("tasks", {})
    assert tasks == dict(Counter(row["task_type"] for row in rows))
    assert sum(tasks.values()) == result["count"]


def test_second_import_counts_only_new_examples(tmp_path, ingest):
    first = [example(task, i) for i, task in enumerate(["sort_a", "sort_b", "sort_a", "sort_b"])]
    second = [example("sort_b", i) for i in (4, 5)]

    result = ingest(tmp_path, first)
    check_store(tmp_path, first)
    check_report(result, first)

    result = ingest(tmp_path, second)
    check_store(tmp_path, first + second)
    check_report(result, second)


@pytest.mark.parametrize("seed", range(10))
def test_batch_orders(seed, tmp_path, ingest):
    rng = Random(seed)
    primary, independent = tmp_path / "primary", tmp_path / "independent"
    history, other_history = [], []
    previous = [example("sort_a", 0)]
    reports = []
    actions = rng.choices(
        ["fresh", "repeat", "empty", "truncated", "concurrent"],
        weights=[40, 25, 10, 10, 15],
        k=50,
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        for step, action in enumerate(actions, start=1):
            batch = [
                example(rng.choice(["sort_a", "sort_b"]), step * 10 + i)
                for i in range(rng.randint(1, 5))
            ]
            if action == "truncated":
                with pytest.raises(json.JSONDecodeError):
                    ingest(primary, batch, truncated=True)
            else:
                if action == "repeat":
                    batch = previous
                elif action == "empty":
                    batch = []

                if action == "concurrent":
                    other = [example("sort_b", 1000 + step)]
                    with require_overlapping_imports():
                        left = pool.submit(ingest, primary, batch)
                        right = pool.submit(ingest, independent, other)
                        result = left.result()
                        reports.append((right.result(), other))
                    other_history.extend(other)
                else:
                    result = ingest(primary, batch)

                reports.append((result, batch))
                history.extend(batch)
                if batch:
                    previous = batch

            check_store(primary, history)
            check_store(independent, other_history)

    # Exercise the full sequence even when an early report has cumulative counts.
    for result, batch in reports:
        check_report(result, batch)
