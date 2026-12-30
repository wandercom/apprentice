"""Compare acknowledged writes, independently decoded JSONL and public store views."""

import json
from collections import Counter
from random import Random

import pytest
from pydantic import ValidationError

from apprentice.cli import cli
from apprentice.training_data_store import TrainingDataStore, TrainingDataStoreConfig, TrainingExample


def _open_store(root):
    store = TrainingDataStore()
    store.initialize(TrainingDataStoreConfig(base_dir=str(root), holdout_percentage=0.5))
    return store


def _read_records(path):
    records = Counter()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = TrainingExample.model_validate_json(line)
            except ValidationError:
                continue
            records[record.model_dump_json()] += 1
    return records


def _differences(root, store, acknowledged):
    listed = store.get_task_types()
    populated = []
    differences = []
    for task, expected in acknowledged.items():
        records = _read_records(root / f"{task}.jsonl")
        if records:
            populated.append(task)
        training = list(store.iter_training_examples(task))
        validation = list(store.iter_validation_examples(task))
        exported = Counter(row.model_dump_json() for row in training + validation)
        count = store.get_example_count(task)
        if records != expected:
            differences.append(f"{task}: missing writes {expected - records}, extra rows {records - expected}")
        if exported != records:
            differences.append(f"{task}: missing exports {records - exported}, extra exports {exported - records}")
        actual = (count.total, count.training, count.validation)
        wanted = (len(training) + len(validation), len(training), len(validation))
        if actual != wanted:
            differences.append(f"{task}: counts {actual} vs exports {wanted}")
    if sorted(listed) != sorted(populated):
        differences.append(f"listed {listed} vs populated {populated}")
    return differences


def _exercise(root, actions, seed=None):
    store = _open_store(root)
    acknowledged = {}
    prefix = []
    first_failure = None

    for step, (action, task) in enumerate(actions):
        prefix.append((action, task))
        path = root / f"{task}.jsonl"
        expected = acknowledged.setdefault(task, Counter())
        try:
            if action in ("append", "two_writers"):
                # Initialize both before either writes. Reopening between writes
                # would refresh the second writer's cached counts.
                writers = [store]
                if action == "two_writers":
                    writers.append(_open_store(root))
                for index, writer in enumerate(writers):
                    example = TrainingExample(
                        task_type=task,
                        input=f"sample-{step}-{index}",
                        output="synthetic",
                        timestamp="2025-01-01T00:00:00Z",
                    )
                    key = example.model_dump_json()
                    writer.add_example(example)
                    expected[key] += 1
            elif action == "partial":
                with path.open("a", encoding="utf-8") as stream:
                    stream.write('{"input":')
            elif action == "invalid":
                with path.open("a", encoding="utf-8") as stream:
                    stream.write("{}\n")
                store = _open_store(root)
            elif action == "remove":
                path.unlink(missing_ok=True)
                expected.clear()
                store = _open_store(root)
            elif action == "reopen":
                store = _open_store(root)
            else:
                raise ValueError(action)

            differences = _differences(root, store, acknowledged)
        except Exception as exc:
            raise AssertionError(f"seed={seed}, action prefix={prefix}") from exc

        # Finish the whole trace even when an early mismatch later repairs itself.
        if differences and first_failure is None:
            first_failure = f"seed={seed}, action prefix={prefix}: {differences}"

    if first_failure:
        pytest.fail(first_failure)


def test_append_after_unfinished_line(tmp_path):
    _exercise(tmp_path, [("partial", "alpha"), ("append", "alpha")])


@pytest.mark.parametrize("prefix", ["", '{"input":'], ids=["clean", "unfinished"])
@pytest.mark.parametrize("bulk", [False, True], ids=["single", "batch"])
def test_append_result_matches_export(tmp_path, prefix, bulk):
    store = _open_store(tmp_path)
    path = tmp_path / "alpha.jsonl"
    path.write_text(prefix, encoding="utf-8")
    example = TrainingExample(
        task_type="alpha",
        input="sample-1-0",
        output="synthetic",
        timestamp="2025-01-01T00:00:00Z",
    )
    result = store.add_examples([example])[0] if bulk else store.add_example(example)

    assert result.example_count == 1
    assert result.training_count + result.validation_count == 1
    assert _differences(tmp_path, store, {"alpha": Counter([example.model_dump_json()])}) == []


def test_reopen_after_removing_populated_file(tmp_path):
    _exercise(tmp_path, [("append", "alpha"), ("remove", "alpha")])


@pytest.mark.parametrize("remove_counts", [False, True], ids=["intact", "missing"])
def test_append_preserves_other_task_counts(tmp_path, remove_counts):
    store = _open_store(tmp_path)
    counts_path = tmp_path / "_counts.json"
    alpha = TrainingExample(
        task_type="alpha",
        input="x",
        output="A",
        timestamp="2025-01-01T00:00:00Z",
        metadata={},
    )
    beta = alpha.model_copy(update={"task_type": "beta", "output": "B"})
    assert store.add_example(alpha).example_count == 1
    if remove_counts:
        counts_path.unlink()
    assert store.add_example(beta).example_count == 1

    assert store.get_task_types() == ["alpha", "beta"]
    assert json.loads(counts_path.read_text(encoding="utf-8")) == {"alpha": 1, "beta": 1}
    for example in (alpha, beta):
        count = store.get_example_count(example.task_type)
        assert (count.total, count.training, count.validation) == (1, 1, 0)
        assert store.iter_training_examples(example.task_type) == [example]
        assert store.iter_validation_examples(example.task_type) == []


def test_independent_writers_share_one_task(tmp_path):
    _exercise(tmp_path, [("two_writers", "alpha")])


@pytest.mark.parametrize("overlap", [False, True], ids=["sequential", "overlap"])
@pytest.mark.parametrize("bulk", [False, True], ids=["single", "batch"])
def test_writer_finishing_last_preserves_newer_count(tmp_path, monkeypatch, bulk, overlap):
    store = _open_store(tmp_path)

    def write(output):
        example = TrainingExample(
            task_type="alpha",
            input="x",
            output=output,
            timestamp="2025-01-01T00:00:00Z",
            metadata={},
        )
        return store.add_examples([example])[0] if bulk else store.add_example(example)

    compute = store._compute_split_counts

    def pause_after_scan(task):
        counts = compute(task)
        monkeypatch.setattr(store, "_compute_split_counts", compute)
        assert write("B").example_count == 2
        return counts

    if overlap:
        monkeypatch.setattr(store, "_compute_split_counts", pause_after_scan)
    assert write("A").example_count == 1
    if not overlap:
        assert write("B").example_count == 2

    assert [row.output for row in store.iter_training_examples("alpha")] == ["A", "B"]
    assert store.iter_validation_examples("alpha") == []
    assert json.loads((tmp_path / "_counts.json").read_text(encoding="utf-8")) == {"alpha": 2}
    count = store.get_example_count("alpha")
    assert (count.total, count.training, count.validation) == (2, 2, 0)


def test_reopen_with_only_empty_object(tmp_path):
    _exercise(tmp_path, [("invalid", "alpha")])


def _actions(seed):
    rng = Random(seed)
    for _ in range(50):
        action = rng.choices(
            ["append", "two_writers", "partial", "invalid", "remove", "reopen"],
            weights=[45, 10, 10, 10, 10, 15],
        )[0]
        yield action, rng.choice(["alpha", "beta", "gamma"])


@pytest.mark.parametrize("seed", range(10))
def test_seeded_listing_orders(tmp_path, seed):
    _exercise(tmp_path, _actions(seed), seed)


def test_cli_failure_returns(tmp_path, monkeypatch):
    # Keep main's process-wide signal and logging setup out of the test runner.
    monkeypatch.setattr(cli.signal, "signal", lambda *args: None)
    monkeypatch.setattr(cli, "configure_logging", lambda verbose: None)
    assert cli.main(["report", "--unknown-option"]) == 2
    assert cli.main(["--config", str(tmp_path / "missing.yaml"), "report"]) == 1


def test_append_after_counts_truncated(tmp_path):
    store = _open_store(tmp_path)
    counts = tmp_path / "_counts.json"
    counts.write_bytes(b"")
    example = TrainingExample(
        task_type="alpha", input="x", output="A", timestamp="2025-01-01T00:00:00Z"
    )
    errors = []
    for _ in range(2):
        try:
            result = store.add_example(example)
        except IOError as exc:
            errors.append(str(exc))
        else:
            break

    records = _read_records(tmp_path / "alpha.jsonl")
    assert (errors, records) == ([], Counter([example.model_dump_json()]))
    assert result.example_count == 1
    assert json.loads(counts.read_text(encoding="utf-8")) == {"alpha": 1}
    assert _differences(tmp_path, store, {"alpha": records}) == []


def test_independent_writers_overlap_before_count_save(tmp_path, monkeypatch):
    first = _open_store(tmp_path)
    second = _open_store(tmp_path)
    a = TrainingExample(
        task_type="alpha", input="x", output="A", timestamp="2025-01-01T00:00:00Z"
    )
    b = a.model_copy(update={"output": "B"})
    save = first._save_counts

    def finish_second_before_first():
        # Both rows reach disk before the first writer saves its stale total.
        second.add_example(b)
        save()

    monkeypatch.setattr(first, "_save_counts", finish_second_before_first)
    first.add_example(a)
    expected = Counter([a.model_dump_json(), b.model_dump_json()])
    assert _differences(tmp_path, first, {"alpha": expected}) == []
    assert _differences(tmp_path, second, {"alpha": expected}) == []
