"""Recovery regressions for PACT:339426:training_data_store."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from random import Random
from threading import Barrier, Lock
from unittest.mock import Mock, patch

import pytest

from apprentice import training_data_store as storage


def open_store(path):
    store = storage.TrainingDataStore()
    store.initialize(storage.TrainingDataStoreConfig(base_dir=str(path), holdout_percentage=0.5))
    return store


def example(number):
    return storage.TrainingExample(
        task_type="sample",
        input=f"item-{number}",
        output=f"answer-{number}",
        timestamp="2025-01-01T00:00:00Z",
    )


def check_store(store, expected):
    training = list(store.iter_training_examples("sample"))
    validation = list(store.iter_validation_examples("sample"))
    counts = store.get_example_count("sample")
    assert Counter(row.model_dump_json() for row in training + validation) == expected
    assert (counts.training, counts.validation) == (len(training), len(validation))
    assert counts.total == len(training) + len(validation) == expected.total()


def interrupt_and_retry(store, path, row):
    @contextmanager
    def interrupt_append(filename, mode, **kwargs):
        with open(filename, mode, **kwargs) as stream:
            if mode != "a" or Path(filename) != path / "sample.jsonl":
                yield stream
                return

            def partial_write(line):
                written = stream.write(line[:12])
                assert written == 12
                stream.flush()
                raise OSError("interrupted append")

            writer = Mock(wraps=stream)
            writer.write.side_effect = partial_write
            yield writer

    with patch.object(storage, "open", interrupt_append, create=True):
        with pytest.raises(OSError, match="interrupted append"):
            store.add_example(row)

    recovered = open_store(path)
    recovered.add_example(row)
    return recovered


def append_concurrently(path, rows):
    writers = [open_store(path), open_store(path)]
    ready = Barrier(2, timeout=5)
    save_lock = Lock()

    def append(writer, row):
        save = writer._save_counts

        def synchronized_save():
            ready.wait()
            # Isolate lost updates from overlapping writes to the JSON file.
            with save_lock:
                return save()

        with patch.object(writer, "_save_counts", synchronized_save):
            writer.add_example(row)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(append, writers, rows))
    # initialize() would repair the persisted total before we could inspect it.
    return writers[0]


def test_interrupted_append_then_retry(tmp_path):
    row = example(0)
    recovered = interrupt_and_retry(open_store(tmp_path), tmp_path, row)
    check_store(recovered, Counter([row.model_dump_json()]))


def test_concurrent_count_updates(tmp_path):
    rows = [example(0), example(1)]
    writer = append_concurrently(tmp_path, rows)
    check_store(writer, Counter(row.model_dump_json() for row in rows))


@pytest.mark.parametrize("bulk", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_append_result_after_count_save(tmp_path, bulk, overlap):
    store = open_store(tmp_path)
    rows = [example(0), example(1)]
    save = store._save_counts

    def append(row):
        return store.add_examples([row])[0] if bulk else store.add_example(row)

    def save_then_append():
        counts = save()
        with patch.object(store, "_save_counts", save):
            assert append(rows[1]).example_count == 2
        return counts

    with patch.object(store, "_save_counts", save_then_append if overlap else save):
        result = append(rows[0])
    expected = (2, 1, 1, False) if overlap else (1, 0, 1, False)
    assert (result.example_count, result.training_count, result.validation_count, result.batch_ready) == expected
    if not overlap:
        assert append(rows[1]).example_count == 2
    check_store(store, Counter(row.model_dump_json() for row in rows))


@pytest.mark.parametrize("action", ["remove", "invalid", "keep"])
def test_reopen_counts_readable_rows(tmp_path, action):
    store = open_store(tmp_path)
    path = tmp_path / "sample.jsonl"
    row = example(0)
    if action == "invalid":
        path.write_text("{}\n", encoding="utf-8")
    else:
        store.add_example(row)
        if action == "remove":
            path.unlink()

    reopened = open_store(tmp_path)
    assert reopened.get_task_types() == (["sample"] if action == "keep" else [])
    check_store(reopened, Counter([row.model_dump_json()]) if action == "keep" else Counter())


def test_save_without_return_during_overlap(tmp_path):
    first = open_store(tmp_path)
    second = open_store(tmp_path)
    save = first._save_counts
    rows = [example(0), example(1)]

    def save_after_second():
        second.add_example(rows[1])
        save()

    with patch.object(first, "_save_counts", save_after_second):
        assert first.add_example(rows[0]).example_count == 2
    check_store(first, Counter(row.model_dump_json() for row in rows))


@pytest.mark.parametrize("during_save", [True, False])
def test_task_types_during_count_update(tmp_path, during_save):
    store = open_store(tmp_path)
    row = example(0)
    observed = []

    @contextmanager
    def read_after_close(filename, mode, **kwargs):
        with open(filename, mode, **kwargs) as stream:
            yield stream
        if during_save and mode == "w" and Path(filename) == tmp_path / "_counts.json.tmp":
            observed.append(pool.submit(store.get_task_types).result(timeout=5))

    with ThreadPoolExecutor(max_workers=1) as pool:
        with patch.object(storage, "open", read_after_close, create=True):
            result = store.add_example(row)
        if not during_save:
            observed.append(pool.submit(store.get_task_types).result(timeout=5))

    assert observed == [["sample"]]
    assert (result.example_count, result.training_count, result.validation_count) == (1, 0, 1)
    assert result.batch_ready is False
    assert json.loads((tmp_path / "_counts.json").read_text(encoding="utf-8")) == {"sample": 1}
    check_store(store, Counter([row.model_dump_json()]))


@pytest.mark.parametrize("action", ["retry", "concurrent", "sequential"])
def test_persisted_appends(tmp_path, action):
    rows = [example(0), example(1)]
    if action == "retry":
        rows = rows[:1]
        interrupt_and_retry(open_store(tmp_path), tmp_path, rows[0])
    elif action == "concurrent":
        append_concurrently(tmp_path, rows)
    else:
        store = open_store(tmp_path)
        for row in rows:
            store.add_example(row)

    lines = (tmp_path / "sample.jsonl").read_text(encoding="utf-8").splitlines()
    stored = [json.loads(line) for line in lines]
    assert sorted(stored, key=lambda row: row["input"]) == [row.model_dump() for row in rows]
    assert json.loads((tmp_path / "_counts.json").read_text(encoding="utf-8")) == {"sample": len(rows)}


@pytest.mark.parametrize("separator", ["\r", "\n", "\r\n"])
@pytest.mark.parametrize("fragment", ["", '{"input":'])
@pytest.mark.parametrize("bulk", [False, True])
def test_append_preserves_line_endings(tmp_path, separator, fragment, bulk):
    rows = [example(0), example(1), example(2)]
    prefix = rows[0].model_dump_json() + separator + rows[1].model_dump_json() + separator
    path = tmp_path / "sample.jsonl"
    path.write_bytes((prefix + fragment).encode("utf-8"))
    store = open_store(tmp_path)
    if bulk:
        store.add_examples(rows[2:])
    else:
        store.add_example(rows[2])

    assert path.read_bytes().startswith(prefix.encode("utf-8"))
    assert json.loads((tmp_path / "_counts.json").read_text(encoding="utf-8")) == {"sample": 3}
    check_store(store, Counter(row.model_dump_json() for row in rows))


def test_bulk_append_preserves_complete_record_without_newline(tmp_path):
    rows = [example(0), example(1)]
    (tmp_path / "sample.jsonl").write_text(rows[0].model_dump_json(), encoding="utf-8")
    store = open_store(tmp_path)
    store.add_examples(rows[1:])
    check_store(store, Counter(row.model_dump_json() for row in rows))


@pytest.mark.parametrize("bulk", [False, True])
@pytest.mark.parametrize("task", ["beta", "alpha"])
@pytest.mark.parametrize("tail", [b"", b"\xc3", b"\xe2\x82", b"\xf0\x9f\x98"])
def test_append_after_interrupted_utf8(tmp_path, bulk, task, tail):
    store = storage.TrainingDataStore()
    store.initialize(storage.TrainingDataStoreConfig(base_dir=str(tmp_path), holdout_percentage=0))
    (tmp_path / f"{task}.jsonl").write_bytes(b'{"input":"' + tail)
    row = storage.TrainingExample(
        input="x",
        output="A",
        task_type="alpha",
        timestamp="2025-01-01T00:00:00Z",
        metadata={},
    )

    result = store.add_examples([row])[0] if bulk else store.add_example(row)
    assert (result.example_count, result.training_count, result.validation_count) == (1, 1, 0)
    assert store.get_task_types() == ["alpha"]
    for name, expected in [("alpha", [row]), ("beta", [])]:
        assert list(store.iter_training_examples(name)) == expected
        assert list(store.iter_validation_examples(name)) == []
        counts = store.get_example_count(name)
        assert (counts.total, counts.training, counts.validation) == (len(expected), len(expected), 0)


@pytest.mark.parametrize("seed", range(10))
def test_seeded_recovery(tmp_path, seed):
    rng = Random(seed)
    actions = rng.choices(
        ["append", "reopen", "retry", "concurrent"],
        weights=[6, 2, 1, 1],
        k=50,
    )
    store = open_store(tmp_path)
    expected = Counter()
    failures = []
    for step, action in enumerate(actions, start=1):
        rows = []
        if action == "reopen":
            store = open_store(tmp_path)
        elif action == "concurrent":
            rows = [example(2 * step), example(2 * step + 1)]
            store = append_concurrently(tmp_path, rows)
        else:
            row = example(rng.randrange(8))
            rows = [row]
            if action == "retry":
                store = interrupt_and_retry(store, tmp_path, row)
            else:
                store.add_example(row)

        expected.update(row.model_dump_json() for row in rows)
        try:
            check_store(store, expected)
        except AssertionError as error:
            # Exercise the entire trace even when an early action loses data.
            failures.append(f"step {step} ({action}): {error}")

    if failures:
        pytest.fail(f"seed {seed}, {len(failures)} failed checks, first failure at {failures[0]}")
