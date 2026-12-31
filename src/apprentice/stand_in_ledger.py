"""The stand-in's record on disk: numbered lines that are only ever added.

Several processes may share one file. If a line can't be saved, the file is set
aside, so that a restart can't bring back a pass that a mistake had ended.
"""

import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_PACT_KEY = "PACT:stand_in_ledger"


class Ledger:
    """Hand back each saved entry once, and add new ones in turn."""

    def __init__(self, path: Path):
        self._path = Path(path)
        self._lock_path = self._path.with_name(self._path.name + ".lock")
        self.stopped_path = self._path.with_name(self._path.name + ".stopped")
        self._read_to = 0
        self._count = 0

    def has_news(self) -> bool:
        """Has any process changed the file since this one last read it?"""
        size = self._path.stat().st_size if self._path.exists() else 0
        return self.stopped_path.exists() or size != self._read_to

    @contextmanager
    def turn(self) -> Iterator[list[dict]]:
        """Keep other processes out, and start with what they have added."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            if self.stopped_path.exists():
                raise OSError(f"{self.stopped_path} holds a record that missed a result")
            yield self._read()
        finally:
            os.close(descriptor)

    def add(self, entry: dict) -> None:
        """Save one entry. Call it only inside a turn."""
        line = (json.dumps({"n": self._count + 1, **entry}) + "\n").encode()
        try:
            with self._path.open("ab") as file:
                file.write(line)
                file.flush()
                os.fsync(file.fileno())
        except OSError:
            if self._path.exists():
                os.truncate(self._path, self._read_to)
            raise
        self._count += 1
        self._read_to += len(line)

    def set_aside(self) -> None:
        """Rename the file. That needs no space, so it works on a full disk."""
        if self._path.exists():
            os.replace(self._path, self.stopped_path)

    def _read(self) -> list[dict]:
        data = self._path.read_bytes() if self._path.exists() else b""
        if len(data) < self._read_to:
            raise ValueError(f"{self._path} lost entries that were already read")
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
