"""Decide which kinds of request a cheap stand-in may answer, and take them back.

A stand-in earns one kind of request at a time, for one exact version, by
passing an exam on cases that somebody other than the two models has settled.
One settled mistake takes that kind back at once. Agreement with the costly
model is never counted as proof: where the two differ, the case waits for
somebody to settle it, and so do some of the cases where they agree.
"""

import json
import os
import random
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple, Optional

from pydantic import BaseModel, ConfigDict, Field

from apprentice.trial_bar import clears

_PACT_KEY = "PACT:stand_in"
_DAY = 86_400
_REMEMBERED_ANSWERS = 10_000


class StandInRules(BaseModel):
    """What a stand-in must show, and how closely it is watched afterwards."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    # The share it must be right on, and the chance we accept of being fooled.
    mark: float = Field(default=0.98, gt=0.5, lt=1.0)
    risk: float = Field(default=0.05, gt=0.0, le=0.2)
    # The share of requests that both models answer. It can't be turned off.
    check_share: float = Field(default=0.10, ge=0.01, le=1.0)
    # The share of those that wait for somebody even when both models agree,
    # because they can be wrong together.
    agreed_share: float = Field(default=0.10, ge=0.0, le=1.0)
    # The field of a JSON answer that names its kind. None: one kind per task.
    kind_field: Optional[str] = None
    # The fields that must be the same in both answers. Empty: all of them.
    match_fields: list[str] = Field(default_factory=list)
    # Names whatever answers before the stand-in. A new faster path takes the
    # easy requests, so changing this makes every kind prove itself again. The
    # old settled cases may be used, but only those the faster path leaves.
    in_front: str = ""
    # Unsettled cases a kind may have before it is paused.
    max_waiting: int = Field(default=5, ge=1)
    good_for_days: int = Field(default=90, ge=1)


class ExamCase(NamedTuple):
    """One held-back case. `right` is None when nobody could settle it."""

    case_id: str
    kind: str
    right: Optional[bool]


class Standing(NamedTuple):
    """How a stand-in does on one kind of request."""

    state: str  # unproven, working, paused, expired or withdrawn
    right: int
    total: int
    unknown: int
    mistakes: tuple[str, ...]
    waiting: tuple[str, ...]
    tries: int


class _Answer(NamedTuple):
    task: str
    kind: str
    version: str


class StandInGate:
    """Keeps the settled record in an append-only file and answers from it."""

    def __init__(
        self,
        rules: StandInRules,
        record_path: Path,
        costly_model: str,
        rng: random.Random,
        now: Callable[[], float] = time.time,
    ):
        self._rules = rules
        self._path = Path(record_path)
        self._costly_model = costly_model
        self._rng = rng
        self._now = now
        self._records: dict[tuple[str, str, str, str], dict] = {}
        self._tries: dict[tuple[str, str], int] = {}
        self._answers: OrderedDict[str, _Answer] = OrderedDict()
        if self._path.exists():
            for number, line in enumerate(self._path.read_text("utf-8").splitlines(), 1):
                try:
                    self._apply(json.loads(line))
                except (KeyError, TypeError, ValueError) as error:
                    # Half a record could hide a mistake, so don't guess past it.
                    raise ValueError(f"{self._path} line {number} can't be read") from error

    # -- what the router asks -------------------------------------------------

    def check_due(self) -> bool:
        """Pick requests at random for both models to answer."""
        return self._rng.random() < self._rules.check_share

    def kind_of(self, answer: str) -> Optional[str]:
        """Return the answer's kind, or None when it doesn't have one."""
        if self._rules.kind_field is None:
            return "all"
        try:
            value = json.loads(answer)[self._rules.kind_field]
        except (KeyError, IndexError, TypeError, ValueError):
            return None
        return value if isinstance(value, str) and value else None

    def any_working(self, task: str) -> bool:
        """Is there any kind of this task that a stand-in may answer now?"""
        return any(
            key[0] == task and key[3] == self._rules.in_front and self._state(record) == "working"
            for key, record in self._records.items()
        )

    def works(self, task: str, kind: Optional[str], version: str) -> bool:
        """May this exact version answer this kind of request now?"""
        if kind is None:
            return False
        record = self._records.get(self._key(task, kind, version))
        return record is not None and self._state(record) == "working"

    def answered(self, request_id: str, task: str, kind: str, version: str) -> None:
        """Remember who answered, so that `settle` can find it later."""
        self._answers[request_id] = _Answer(task, kind, version)
        while len(self._answers) > _REMEMBERED_ANSWERS:
            self._answers.popitem(last=False)

    def compare(
        self, request_id: str, task: str, version: str, stand_in: str, costly: str
    ) -> bool:
        """Compare two answers, and say when somebody has to settle the case."""
        kind = self.kind_of(stand_in)
        if kind is None:
            return False
        self.answered(request_id, task, kind, version)
        same = self._compared(stand_in) == self._compared(costly)
        waits = not same or self._rng.random() < self._rules.agreed_share
        if waits and self._key(task, kind, version) in self._records:
            self._write("waits", task, kind, version, case_id=request_id, agreed=same)
        return same

    # -- what the owner tells it ----------------------------------------------

    def exam(
        self, task: str, version: str, cases: Iterable[ExamCase], settled_by: str
    ) -> dict[str, Standing]:
        """Hold one exam per kind. Each one uses up a try for that kind."""
        self._refuse_self_marking(version, settled_by)
        by_kind: dict[str, dict[str, Optional[bool]]] = {}
        for case in cases:
            seen = by_kind.setdefault(case.kind, {})
            record = self._records.get(self._key(task, case.kind, version))
            if case.case_id in seen or (record and case.case_id in record["seen"]):
                raise ValueError(f"case {case.case_id} was already counted for {version}")
            seen[case.case_id] = case.right
        for kind, seen in by_kind.items():
            right = sum(result is True for result in seen.values())
            total = sum(result is not None for result in seen.values())
            tries = self._tries.get((task, kind), 0)
            passed = total > 0 and clears(right, total, self._rules.mark, tries, self._rules.risk).passed
            self._write("exam", task, kind, version, cases=seen, passed=passed, settled_by=settled_by)
        return self.report(task, version)

    def settle(self, request_id: str, stand_in_right: bool, settled_by: str) -> Standing:
        """Settle a live answer. A mistake takes that kind back at once."""
        try:
            answer = self._answers[request_id]
        except KeyError:
            raise KeyError(f"no stand-in answer is remembered for {request_id}") from None
        return self.check(*answer, request_id, stand_in_right, settled_by)

    def check(
        self, task: str, kind: str, version: str, case_id: str, stand_in_right: bool, settled_by: str
    ) -> Standing:
        """Settle one case by name, for an answer `settle` no longer remembers."""
        self._refuse_self_marking(version, settled_by)
        self._write("check", task, kind, version, case_id=case_id, right=stand_in_right, settled_by=settled_by)
        return self._standing(task, kind, self._records[self._key(task, kind, version)])

    def report(self, task: str, version: str) -> dict[str, Standing]:
        """Show every kind apart, because one mean score hides the bad ones."""
        return {
            key[1]: self._standing(task, key[1], record)
            for key, record in sorted(self._records.items())
            if (key[0], key[2], key[3]) == (task, version, self._rules.in_front)
        }

    # -- the record -----------------------------------------------------------

    def _key(self, task: str, kind: str, version: str) -> tuple[str, str, str, str]:
        return (task, kind, version, self._rules.in_front)

    def _compared(self, answer: str) -> object:
        try:
            value = json.loads(answer)
        except ValueError:
            return answer.strip()
        if self._rules.match_fields and isinstance(value, dict):
            return [value.get(field) for field in self._rules.match_fields]
        return value

    def _refuse_self_marking(self, version: str, settled_by: str) -> None:
        if not settled_by.strip() or settled_by in (version, self._costly_model):
            raise ValueError("a case must be settled by somebody other than the two models")

    def _state(self, record: dict) -> str:
        if record["state"] != "working":
            return record["state"]
        if self._now() - record["passed_at"] > self._rules.good_for_days * _DAY:
            return "expired"
        return "paused" if len(record["waiting"]) >= self._rules.max_waiting else "working"

    def _standing(self, task: str, kind: str, record: dict) -> Standing:
        results = record["seen"].values()
        return Standing(
            state=self._state(record),
            right=sum(result is True for result in results),
            total=sum(result is not None for result in results),
            unknown=sum(result is None for result in results),
            mistakes=tuple(case for case, result in record["seen"].items() if result is False),
            waiting=tuple(record["waiting"]),
            tries=self._tries.get((task, kind), 0),
        )

    def _write(self, event: str, task: str, kind: str, version: str, **details: object) -> None:
        entry = {
            "event": event, "at": self._now(), "task": task, "kind": kind,
            "version": version, "in_front": self._rules.in_front, **details,
        }
        # A mistake must count even if the disk is full, but an exam must not.
        if event != "exam":
            self._apply(entry)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")
            file.flush()
            os.fsync(file.fileno())
        if event == "exam":
            self._apply(entry)

    def _apply(self, entry: dict) -> None:
        task, kind = entry["task"], entry["kind"]
        record = self._records.setdefault(
            (task, kind, entry["version"], entry["in_front"]),
            {"state": "unproven", "passed_at": 0.0, "seen": {}, "waiting": {}},
        )
        match entry["event"]:
            case "exam":
                self._tries[(task, kind)] = self._tries.get((task, kind), 0) + 1
                record["seen"].update(entry["cases"])
                record["state"] = "working" if entry["passed"] else "unproven"
                record["passed_at"] = entry["at"]
                record["waiting"].clear()
            case "check":
                record["waiting"].pop(entry["case_id"], None)
                # A mistake stays a mistake if the same case is settled again.
                if record["seen"].get(entry["case_id"]) is not False:
                    record["seen"][entry["case_id"]] = entry["right"]
                if entry["right"] is not True and record["state"] == "working":
                    record["state"] = "withdrawn"
            case "waits":
                record["waiting"][entry["case_id"]] = True
            case other:
                raise ValueError(f"unknown event {other}")
