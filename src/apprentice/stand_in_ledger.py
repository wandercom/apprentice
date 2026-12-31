"""The stand-in's record on disk: numbered lines that are only ever added.

Several processes may share one record. A small file beside it, which is also
their lock, says whether the record is whole and how long it is. It says "open"
before a line is written and "whole" after, so a save that was cut off, or lines
that went missing, show up in every process and after every restart. Its bytes
are replaced in place, which needs no space on a full disk.
"""

import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_PACT_KEY = "PACT:stand_in_ledger"
_OPEN = b"open  %020d\n" % 0


def _whole(size: int) -> bytes:
    return b"whole %020d\n" % size


def _put(descriptor: int, mark: bytes) -> None:
    if os.pwrite(descriptor, mark, 0) != len(mark):
        raise OSError("the record's mark was cut short")
    os.fsync(descriptor)


class Ledger:
    """Hand back each saved entry once, and add new ones in turn."""

    def __init__(self, path: Path):
        self._path = Path(path)
        self._mark_path = self._path.with_name(self._path.name + ".lock")
        self._descriptor = -1
        self._mark = b""
        self._read_to = 0
        self._count = 0

    def has_news(self) -> bool:
        """Has any process changed the record since this one last read it?"""
        mark = self._mark_path.read_bytes() if self._mark_path.exists() else b""
        size = self._path.stat().st_size if self._path.exists() else 0
        return mark != self._mark or size != self._read_to

    @contextmanager
    def turn(self) -> Iterator[list[dict]]:
        """Keep other processes out, and start with what they have added."""
        with self._lock() as self._descriptor:
            mark = os.pread(self._descriptor, len(_OPEN) + 1, 0)
            entries = self._read(mark)
            self._mark = mark
            yield entries

    def add(self, entry: dict, undo: bool = False) -> None:
        """Save one entry. Call it only inside a turn. If it can't be saved, the
        record stays open, unless `undo` says the record is right without it."""
        line = (json.dumps({"n": self._count + 1, **entry}) + "\n").encode()
        _put(self._descriptor, _OPEN)
        try:
            with self._path.open("ab") as file:
                file.write(line)
                file.flush()
                os.fsync(file.fileno())
        except OSError:
            if undo:
                os.truncate(self._path, self._read_to)
                _put(self._descriptor, _whole(self._read_to))
            raise
        self._count += 1
        self._read_to += len(line)
        self._mark = _whole(self._read_to)
        _put(self._descriptor, self._mark)

    def leave_open(self) -> None:
        """Say that a result is missing, so that no process trusts the record."""
        with self._lock() as descriptor:
            _put(descriptor, _OPEN)

    @contextmanager
    def _lock(self) -> Iterator[int]:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self._mark_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield descriptor
        finally:
            os.close(descriptor)

    def _read(self, mark: bytes) -> list[dict]:
        data = self._path.read_bytes() if self._path.exists() else b""
        if (mark or data) and mark != _whole(len(data)) or len(data) < self._read_to:
            raise ValueError(f"{self._path} isn't whole: a save was cut off, or lines went missing")
        entries: list[dict] = []
        for line in data[self._read_to :].splitlines(keepends=True):
            number = self._count + 1
            try:
                entry = json.loads(line)
                if not line.endswith(b"\n") or entry["n"] != number:
                    raise ValueError("cut short, repeated or out of order")
            except (KeyError, TypeError, ValueError) as error:
                # Half a record could hide a mistake, so don't guess past it.
                raise ValueError(f"{self._path} line {number} can't be read") from error
            entries.append(entry)
            self._count = number
        self._read_to = len(data)
        return entries
