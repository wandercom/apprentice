"""When the record can't be trusted, nothing counts as earned."""

import json
import os
import threading
from pathlib import Path

import pytest
from stand_in_helpers import TASK, cases, gate_at


def test_a_restart_keeps_what_was_earned_and_what_was_lost(tmp_path):
    path = tmp_path / "record.jsonl"
    gate = gate_at(path)
    before = gate.exam(TASK, "v1", cases("billing", 60) + cases("account", 60), "people")
    before["billing"] = gate.check(TASK, "billing", "v1", "r1", False, "the customer")
    assert gate_at(path).report(TASK, "v1") == before


def cut_short(lines):
    return [*lines[:-1], lines[-1][:20]]


@pytest.mark.parametrize("damage", [
    cut_short,
    lambda lines: [*lines, lines[-1]],
    lambda lines: [*lines, lines[0]],
    lambda lines: lines[::-1],
    lambda lines: [lines[0], *lines[2:]],
    lambda lines: [*lines[:-1], '{"n": 3}\n'],
], ids=["cut short", "last line twice", "old exam again", "out of order", "line missing", "empty line"])
def test_a_damaged_record_earns_nothing(tmp_path, damage):
    path = tmp_path / "record.jsonl"
    gate = gate_at(path)
    gate.exam(TASK, "v1", cases("billing", 60) + cases("account", 60), "people")
    gate.check(TASK, "billing", "v1", "r1", False, "the customer")
    path.write_text("".join(damage(path.read_text().splitlines(keepends=True))))

    after = gate_at(path)
    assert not after.any_working(TASK)
    with pytest.raises(OSError, match="repair it"):
        after.report(TASK, "v1")


def test_a_record_that_loses_lines_while_running_earns_nothing(gate, tmp_path):
    gate.exam(TASK, "v1", cases("billing", 60), "people")
    (tmp_path / "record.jsonl").write_text("")
    assert not gate.works(TASK, "billing", "v1")


def test_an_exam_written_twice_counts_once(tmp_path):
    path = tmp_path / "record.jsonl"
    gate_at(path).exam(TASK, "v1", cases("billing", 60), "people")
    again = {**json.loads(path.read_text()), "n": 2}
    path.write_text(path.read_text() + json.dumps(again) + "\n")
    assert not gate_at(path).any_working(TASK)


def broken(*args, **kwargs):
    raise OSError("no space left")


class Crash(BaseException):
    """The process dies here, so nothing after this line runs."""


def fail_in_the_line(error, real=os.fsync):
    calls = []

    def fsync(descriptor):
        calls.append(descriptor)
        if len(calls) == 2:  # The first one saves the mark that says "open".
            raise error
        real(descriptor)

    return fsync


@pytest.mark.parametrize("mark_missing", [False, True])
def test_a_record_missing_its_last_lines_or_its_mark_earns_nothing(tmp_path, mark_missing):
    path = tmp_path / "record.jsonl"
    gate = gate_at(path)
    gate.exam(TASK, "v1", cases("billing", 60), "people")
    exam = path.read_bytes()
    gate.check(TASK, "billing", "v1", "r1", False, "the customer")
    if mark_missing:
        (tmp_path / "record.jsonl.lock").unlink()
    path.write_bytes(exam)
    assert not gate_at(path).any_working(TASK)


@pytest.mark.parametrize("where", ["open", "append", "crash"])
def test_a_mistake_that_cannot_be_saved_ends_every_pass_everywhere(tmp_path, monkeypatch, where):
    path = tmp_path / "record.jsonl"
    gate, other = gate_at(path), gate_at(path)
    gate.exam(TASK, "v1", cases("billing", 60), "people")
    assert other.works(TASK, "billing", "v1")

    with monkeypatch.context() as patch:
        if where == "open":
            patch.setattr(Path, "open", broken)
        else:
            patch.setattr("os.fsync", fail_in_the_line(Crash() if where == "crash" else OSError("no space left")))
        with pytest.raises((OSError, Crash)):
            gate.check(TASK, "billing", "v1", "r1", False, "the customer")

    for reader in (other, gate_at(path), *([] if where == "crash" else [gate])):
        assert not reader.works(TASK, "billing", "v1")


def test_a_disk_that_takes_nothing_is_tried_again_until_the_others_know(tmp_path, monkeypatch):
    path = tmp_path / "record.jsonl"
    gate = gate_at(path)
    gate.exam(TASK, "v1", cases("billing", 60), "people")
    with monkeypatch.context() as patch:
        patch.setattr("os.pwrite", broken)
        with pytest.raises(OSError, match="no space"):
            gate.check(TASK, "billing", "v1", "r1", False, "the customer")
        assert not gate.works(TASK, "billing", "v1")
    assert not gate.works(TASK, "billing", "v1")
    assert not gate_at(path).works(TASK, "billing", "v1")


@pytest.mark.parametrize("call", ["stat", "exists", "read_bytes"])
def test_a_record_that_cannot_be_looked_at_earns_nothing(gate, monkeypatch, call):
    gate.exam(TASK, "v1", cases("billing", 60), "people")
    monkeypatch.setattr(Path, call, broken)
    assert not gate.works(TASK, "billing", "v1")


def test_a_reader_waits_for_a_save_in_another_process(tmp_path):
    path = tmp_path / "record.jsonl"
    gate, other = gate_at(path), gate_at(path)
    gate.exam(TASK, "v1", cases("billing", 60), "people")
    assert other.works(TASK, "billing", "v1")
    seen = []
    with gate._turn():
        # The record already says a save is under way when the reader looks.
        os.pwrite(gate._ledger._descriptor, b"open ", 0)
        reader = threading.Thread(target=lambda: seen.append(other.works(TASK, "billing", "v1")))
        reader.start()
        reader.join(0.2)
        assert seen == []
        gate._save(gate._key(TASK, "billing", "v1"), "check", case_id="r1", right=False, settled_by="people")
    reader.join(5)
    assert seen == [False]


def test_an_exam_that_cannot_be_saved_earns_nothing_and_ends_nothing(gate, monkeypatch):
    gate.exam(TASK, "v1", cases("billing", 60), "people")

    with monkeypatch.context() as patch:
        patch.setattr("os.fsync", fail_in_the_line(OSError("no space left")))
        with pytest.raises(OSError):
            gate.exam(TASK, "v2", cases("billing", 60), "people")
    assert gate.works(TASK, "billing", "v1")
    assert not gate.works(TASK, "billing", "v2")
    gate.exam(TASK, "v2", cases("billing", 60), "people")
    assert gate.works(TASK, "billing", "v2")


def test_two_processes_share_one_record(tmp_path):
    path = tmp_path / "record.jsonl"
    one, two = gate_at(path), gate_at(path)
    one.exam(TASK, "v1", cases("billing", 60), "people")
    assert two.works(TASK, "billing", "v1")
    two.check(TASK, "billing", "v1", "r1", False, "the customer")
    assert not one.works(TASK, "billing", "v1")
    assert one.exam(TASK, "v2", cases("billing", 1), "people")["billing"].tries == 2
