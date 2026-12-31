"""Regression coverage for independent batch destinations (PACT:04bd77:audit_log)."""

import json
import logging
import random
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import zip_longest
from threading import Barrier, Event

import pytest

from src import audit_log
from src.audit_log import AuditConfig, AuditEntry, EventType, JsonLinesAuditLogger


@pytest.fixture(autouse=True)
def application_logging(monkeypatch):
    # Start with a fresh logging hierarchy so child-first setup is observable.
    monkeypatch.setattr(logging.Logger, "manager", logging.Manager(logging.root))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def classification(step, path_id, label):
    return {
        "timestamp": f"2025-01-01T00:00:{step:02d}+00:00",
        "task_name": "footpath_classification",
        "event_type": "request_routed",
        "details": {"path_id": path_id, "label": label},
    }


def test_directory_destination_fails_at_construction(tmp_path):
    config = AuditConfig(log_path=str(tmp_path))
    with pytest.raises(IsADirectoryError):
        JsonLinesAuditLogger(config)


def test_opening_b_preserves_a_destination(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first = JsonLinesAuditLogger(AuditConfig(log_path=str(a)))
    second = JsonLinesAuditLogger(AuditConfig(log_path=str(b)))
    expected = classification(0, "trail-0", "paved")

    first.log(AuditEntry(**deepcopy(expected)))

    assert (read_rows(a), read_rows(b)) == ([expected], [])
    assert second.entries_by_task("footpath_classification") == []


def test_import_preserves_child_logging(tmp_path, caplog):
    child = logging.getLogger("apprentice.audit.metrics")
    runpy.run_path(audit_log.__file__)
    child.warning("trail count")
    JsonLinesAuditLogger(AuditConfig(log_path=str(tmp_path / "private.jsonl")))
    child.warning("second count")
    assert "trail count" in caplog.messages and "second count" in caplog.messages


def test_batch_preserves_shared_propagation(tmp_path, caplog):
    shared = logging.getLogger("apprentice.audit")
    shared.propagate = True
    runpy.run_path(audit_log.__file__)  # Load after the host has configured logging.
    assert shared.propagate is True
    batch = JsonLinesAuditLogger(AuditConfig(log_path=str(tmp_path / "private.jsonl")))
    assert shared.propagate is True
    with caplog.at_level(logging.INFO):
        batch.log(AuditEntry(**classification(0, "trail-0", "paved")))
    assert "trail-0" not in caplog.text


@pytest.mark.parametrize("exclude", ["disabled", "filter", "global"])
def test_batch_resumes_after_info_logging_is_restored(tmp_path, capsys, exclude):
    shared = logging.getLogger("apprentice.audit")
    reject = logging.Filter("another.channel")
    shared.disabled = exclude == "disabled"
    if exclude == "filter":
        shared.addFilter(reject)
    path = tmp_path / "private.jsonl"
    batch = JsonLinesAuditLogger(AuditConfig(log_path=str(path), log_to_stdout=True))
    if exclude == "global":
        logging.disable(logging.INFO)
    batch.log(AuditEntry(**classification(0, "trail-0", "paved")))
    assert read_rows(path) == [] and capsys.readouterr().out == ""
    logging.disable(logging.NOTSET)
    shared.disabled = False
    shared.removeFilter(reject)
    accepted = classification(1, "trail-1", "gravel")
    batch.log(AuditEntry(**deepcopy(accepted)))
    assert read_rows(path) == [accepted] == [json.loads(capsys.readouterr().out)]


@pytest.mark.parametrize("stdout", [False, True])
def test_notset_batch_follows_parent_level(tmp_path, caplog, capsys, stdout):
    path = tmp_path / "inherited.jsonl"
    expected = classification(1, "trail-1", "gravel")
    with caplog.at_level(logging.WARNING, logger="apprentice"):
        batch = JsonLinesAuditLogger(AuditConfig(log_path=str(path), log_level="NOTSET", log_to_stdout=stdout))
        batch.log(AuditEntry(**classification(0, "trail-0", "paved")))
        assert read_rows(path) == []
    with caplog.at_level(logging.INFO, logger="apprentice"):
        batch.log(AuditEntry(**deepcopy(expected)))
        assert read_rows(path) == [expected]
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == ([expected] if stdout else [])


def test_earlier_writer_follows_same_path_rotation(tmp_path):
    path = tmp_path / "audit.jsonl"
    config = AuditConfig(log_path=str(path), max_file_size_mb=1)
    first = JsonLinesAuditLogger(config)
    first.log(large_entry("first", 550_000))
    second = JsonLinesAuditLogger(config)
    second.log(large_entry("second", 550_000))
    first.log(large_entry("third", 1))
    assert [row["task_name"] for row in read_rows(tmp_path / "audit.jsonl.1")] == ["first"]
    assert [row["task_name"] for row in read_rows(path)] == ["second", "third"]


def test_rotation_counts_appends_by_other_open_writer(tmp_path):
    path = tmp_path / "shared.jsonl"
    config = AuditConfig(log_path=str(path), max_file_size_mb=1)
    first, second = JsonLinesAuditLogger(config), JsonLinesAuditLogger(config)
    first.log(large_entry("east", 550_000))
    second.log(large_entry("west", 550_000))
    assert path.stat().st_size <= 1024 * 1024
    assert [row["task_name"] for row in read_rows(path)] == ["west"]
    assert [row["task_name"] for row in read_rows(tmp_path / "shared.jsonl.1")] == ["east"]


@pytest.mark.parametrize("relative", [False, True])
def test_equal_timestamp_range_is_local_to_each_file(tmp_path, monkeypatch, relative):
    batches = []
    # Write before opening the next batch to isolate range reads from redirection.
    for name in ("east", "west"):
        path = tmp_path / name / ".apprentice/audit.log" if relative else tmp_path / f"{name}.jsonl"
        if relative:
            path.parent.mkdir(parents=True)
            monkeypatch.chdir(tmp_path / name)
        logger = JsonLinesAuditLogger(AuditConfig(log_path=".apprentice/audit.log" if relative else str(path)))
        row = classification(0, name, "paved")
        logger.log(AuditEntry(**deepcopy(row)))
        batches.append((logger, row, path))

    for logger, row, path in batches:
        stamp = row["timestamp"]
        assert read_rows(path) == [row]
        assert logger.entries_by_task(row["task_name"]) == [AuditEntry(**row)]
        assert logger.entries_by_type(EventType.request_routed) == [AuditEntry(**row)]
        assert [e.model_dump(mode="json") for e in logger.entries_in_range(stamp, stamp)] == [row]


def check_order(failures, context, expected, actual):
    for index, (wanted, found) in enumerate(zip_longest(expected, actual, fillvalue="<missing>")):
        if index >= min(len(expected), len(actual)) or wanted != found:
            failures.append(f"{context}: expected {len(expected)} ordered records, got {len(actual)}, "
                            f"row[{index}] expected {wanted!r}, got {found!r}")
            break


@pytest.mark.parametrize("seed", range(10))
def test_batch_file_orders(tmp_path, seed):
    rng = random.Random(seed)
    ledger, batches, failures = {}, {}, []

    for step in range(50):
        action = rng.choices(["open", "classify", "tie", "correct"], weights=[1, 5, 2, 2])[0]
        if not batches or action == "open":
            path = tmp_path / f"batch-{step}.jsonl"
            batches[path] = JsonLinesAuditLogger(AuditConfig(log_path=str(path)))
            ledger[path] = []
        else:
            path = rng.choice(list(batches))
            history = ledger[path]
            row = classification(step, f"trail-{step}", rng.choice(["paved", "gravel"]))
            if history and action == "tie":
                row["timestamp"] = history[-1]["timestamp"]
            elif history and action == "correct":
                previous = history[-1]["details"]
                label = "gravel" if previous["label"] == "paved" else "paved"
                row["details"] = {"path_id": previous["path_id"], "label": label, "correction": True}
            batches[path].log(AuditEntry(**deepcopy(row)))
            history.append(row)

        # Finish all 50 actions even when an earlier write went to the wrong file.
        for destination, logger in batches.items():
            expected = ledger[destination]
            context = f"step {step}, {action} on {path.name}, {destination.name}"
            check_order(failures, f"{context} JSONL", expected, read_rows(destination))
            stamp = expected[-1]["timestamp"] if expected else "2025-01-01T00:00:00+00:00"
            tied = [record for record in expected if record["timestamp"] == stamp]
            for name, wanted, report in (
                ("task", expected, logger.entries_by_task("footpath_classification")),
                ("type", expected, logger.entries_by_type(EventType.request_routed)),
                (f"range at {stamp}", tied, logger.entries_in_range(stamp, stamp)),
            ):
                check_order(failures, f"{context} {name}", wanted, [e.model_dump(mode="json") for e in report])

    assert not failures, "\n".join(failures[:6])


def large_entry(name, size):
    return AuditEntry(task_name=name, event_type="request_routed", details={"text": "x" * size})


@pytest.mark.parametrize("name, slot", [("trail.jsonl", 1), ("trail.01", 2)])
def test_rotation_backup_cannot_be_another_batch(tmp_path, name, slot):
    path = tmp_path / name
    backup = tmp_path / f"{name}.{slot}"
    batch = JsonLinesAuditLogger(AuditConfig(log_path=str(path), max_file_size_mb=1, backup_count=slot))
    with pytest.raises(ValueError, match="backup"):
        JsonLinesAuditLogger(AuditConfig(log_path=str(backup)))
    assert not backup.exists()

    for i in range(slot + 1):
        batch.log(large_entry(f"trail-{i}", 550_000))
    assert [row["task_name"] for row in read_rows(path)] == [f"trail-{slot}"]
    alias = tmp_path / "alias.jsonl"
    alias.symlink_to(backup)
    for destination in (backup, alias):
        with pytest.raises(ValueError, match="backup"):
            JsonLinesAuditLogger(AuditConfig(log_path=str(destination)))
    assert [row["task_name"] for row in read_rows(backup)] == ["trail-0"]


@pytest.mark.parametrize("writers, size, prefill", [(2, 120_000, 4), (8, 550_000, 0)])
@pytest.mark.parametrize("no_fcntl", [False, True])
def test_concurrent_rotation_preserves_records(tmp_path, writers, size, prefill, no_fcntl, monkeypatch):
    api = vars(audit_log)
    if no_fcntl:
        monkeypatch.setitem(sys.modules, "fcntl", None)
        api = runpy.run_path(audit_log.__file__)
    path = tmp_path / "shared.jsonl"
    config = api["AuditConfig"](log_path=str(path), max_file_size_mb=1, backup_count=max(5, writers - 1))
    batches = [api["JsonLinesAuditLogger"](config) for _ in range(writers)]
    expected = [f"first{i}" for i in range(prefill)]
    for name in expected:
        batches[0].log(large_entry(name, 950_000))

    names = ["east", "west"] + [f"trail{i}" for i in range(2, writers)]
    start = Barrier(writers)

    def write(batch, name):
        entry = large_entry(name, size)
        start.wait(timeout=5)
        batch.log(entry)

    with ThreadPoolExecutor(max_workers=writers) as pool:
        list(pool.map(write, batches, names))

    files = list(tmp_path.glob("shared.jsonl*"))
    actual = [row["task_name"] for file in files for row in read_rows(file)]
    assert sorted(actual) == sorted(expected + names)
    assert all(file.stat().st_size <= 1024 * 1024 for file in files)


def test_paused_rollover_check_does_not_block_another_file(tmp_path, monkeypatch):
    first = JsonLinesAuditLogger(AuditConfig(log_path=str(tmp_path / "a.jsonl")))
    second = JsonLinesAuditLogger(AuditConfig(log_path=str(tmp_path / "b.jsonl")))
    handler = first._logger.handlers[0]
    check = handler.shouldRollover
    paused, resume = Event(), Event()

    def pause(record):
        paused.set()
        resume.wait(timeout=10)
        return check(record)

    monkeypatch.setattr(handler, "shouldRollover", pause)
    row = classification(0, "trail-0", "paved")
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(first.log, AuditEntry(**row))
        try:
            assert paused.wait(timeout=5)
            pool.submit(second.log, AuditEntry(**row)).result(timeout=5)
            assert read_rows(tmp_path / "b.jsonl") == [row]
        finally:
            resume.set()
        pending.result()


@pytest.mark.parametrize("filename, backups", [
    ("x" * 245 + ".jsonl", 5), ("b.jsonl", 5), ("walks.20261231", 0), ("walks.1", 0),
], ids=["long", "occupied", "dated", "numeric"])
def test_batch_write_needs_no_sibling_lock(tmp_path, filename, backups):
    path = tmp_path / filename
    if filename == "b.jsonl":
        (tmp_path / ".b.jsonl.lock").mkdir()
    batch = JsonLinesAuditLogger(AuditConfig(log_path=str(path), backup_count=backups))
    if filename == "walks.1":
        with pytest.raises(ValueError, match="backup"):
            JsonLinesAuditLogger(AuditConfig(log_path=str(tmp_path / "walks")))
    expected = classification(0, "trail-0", "paved")
    batch.log(AuditEntry(**deepcopy(expected)))
    assert read_rows(path) == [expected]
