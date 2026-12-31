"""Decide which kinds of request a cheap stand-in may answer, and take them back.

A stand-in earns one kind of request at a time by passing an exam on cases that
somebody other than the two models has settled. A pass belongs to one model
name, one wording of the task and one set of rules, and ends when any of them
changes. One settled mistake takes that kind back at once. Agreement with the
costly model is never counted as proof: where the two differ, the case waits for
somebody to settle it, and so do some of the cases where they agree.

If the record can't be read or saved, nothing counts as earned.
"""

import json
import logging
import random
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple, Optional

from apprentice.stand_in_ledger import Ledger
from apprentice.stand_in_rules import ExamCase, Standing, StandInRules, Waiting
from apprentice.trial_bar import clears

_PACT_KEY = "PACT:stand_in"
logger = logging.getLogger(__name__)
_DAY = 86_400
_REMEMBERED_ANSWERS = 10_000


class _Key(NamedTuple):
    """What a pass belongs to."""

    task: str
    kind: str
    version: str
    basis: str  # A fingerprint of the task's wording and the rules.


class StandInGate:
    """Keeps the settled record in an append-only file and answers from it."""

    def __init__(
        self,
        rules: StandInRules,
        record_path: Path,
        costly_model: str,
        rng: random.Random,
        now: Callable[[], float] = time.time,
        tasks: Optional[Mapping[str, Mapping[str, object]]] = None,
    ):
        """`tasks` gives each task's prompt and schemas. An answer needs every
        field that "output" lists."""
        self._rules = rules
        self._ledger = Ledger(record_path)
        self._costly_model = costly_model
        self._rng = rng
        self._now = now
        self._tasks = tasks or {}
        self._records: dict[_Key, dict] = {}
        self._tries: dict[tuple[str, str], int] = {}
        self._answers: OrderedDict[str, _Key] = OrderedDict()
        self.unavailable = False  # The record can't be trusted, so nothing is earned.
        self._owes_warning = False
        self._catch_up()

    # -- what the router asks -------------------------------------------------

    def check_due(self) -> bool:
        """Pick requests at random for both models to answer."""
        return self._rng.random() < self._rules.check_share

    def kind_of(self, task: str, answer: str, request: Mapping[str, object]) -> Optional[str]:
        """Return the kind, or None when the answer or the request doesn't fit."""
        return self._rules.kind_of(answer, request, self._definition(task))

    def any_working(self, task: str) -> bool:
        """Is there any kind of this task that a stand-in may answer now?"""
        self._catch_up()
        return any(key.task == task and self._works(key) for key in self._records)

    def works(self, task: str, kind: Optional[str], version: str) -> bool:
        """May this version answer this kind of request now?"""
        self._catch_up()
        return kind is not None and self._works(self._key(task, kind, version))

    def answered(self, request_id: str, task: str, kind: str, version: str) -> None:
        """Remember who answered, so that `settle` can find it later."""
        self._answers[request_id] = self._key(task, kind, version)
        while len(self._answers) > _REMEMBERED_ANSWERS:
            self._answers.popitem(last=False)

    def stands(self, request_id: str) -> bool:
        """Is the kind of this answer still earned, just before it goes out?"""
        self._catch_up()
        key = self._answers.get(request_id)
        return key is not None and self._works(key)

    def compare(self, request_id: str, request: str, stand_in: str, costly: str) -> bool:
        """Compare two answers, and say when somebody has to settle the case."""
        same = self._rules.compared(stand_in) == self._rules.compared(costly)
        if not same or self._rng.random() < self._rules.agreed_share:
            self._wait(request_id, Waiting(request, stand_in, costly))
        return same

    def unchecked(self, request_id: str, request: str, stand_in: str) -> None:
        """A check was due and the costly model couldn't make it. Somebody has
        to, or the stand-in could go on without checks for as long as it likes."""
        self._wait(request_id, Waiting(request, stand_in, None))

    # -- what the owner tells it ----------------------------------------------

    def exam(
        self, task: str, version: str, cases: Iterable[ExamCase], settled_by: str
    ) -> dict[str, Standing]:
        """Hold one exam per kind, with each case under the kind that a live
        request would get. Each exam uses up a try for its kind."""
        self._refuse_self_marking(version, settled_by)
        by_kind: dict[str, dict[str, Optional[bool]]] = {}
        with self._turn():
            for case in cases:
                kind = self.kind_of(task, case.answer, case.request)
                if kind is None:
                    continue  # Live, it would go to the costly model.
                seen = by_kind.setdefault(kind, {})
                record = self._records.get(self._key(task, kind, version))
                if case.case_id in seen or (record and case.case_id in record["seen"]):
                    raise ValueError(f"case {case.case_id} was already counted for {version}")
                seen[case.case_id] = case.right
            for kind, seen in by_kind.items():
                right = sum(result is True for result in seen.values())
                total = sum(result is not None for result in seen.values())
                tries = self._tries.get((task, kind), 0)
                passed = total > 0 and clears(right, total, self._rules.mark, tries, self._rules.risk).passed
                self._save(
                    self._key(task, kind, version), "exam", undo=True,
                    attempt=tries + 1, cases=seen, passed=passed, settled_by=settled_by,
                )
        return self.report(task, version)

    def settle(self, request_id: str, stand_in_right: bool, settled_by: str) -> Standing:
        """Settle a live answer. A mistake takes that kind back at once."""
        self._catch_up()
        key = self._answers.get(request_id) or next(
            (key for key, record in self._records.items() if request_id in record["waiting"]), None
        )
        if key is None:
            raise KeyError(f"no stand-in answer is remembered for {request_id}")
        return self._check(key, request_id, stand_in_right, settled_by)

    def check(
        self, task: str, kind: str, version: str, case_id: str, stand_in_right: bool, settled_by: str
    ) -> Standing:
        """Settle one case by name, for an answer `settle` no longer remembers."""
        return self._check(self._key(task, kind, version), case_id, stand_in_right, settled_by)

    def report(self, task: str, version: str) -> dict[str, Standing]:
        """Show every kind apart, because one mean score hides the bad ones."""
        with self._turn():
            return {
                key.kind: self._standing(key)
                for key in sorted(self._records)
                if key == self._key(task, key.kind, version)
            }

    # -- the record -----------------------------------------------------------

    def _definition(self, task: str) -> Mapping[str, object]:
        return self._tasks.get(task.rsplit(":", 1)[-1], {})

    def _key(self, task: str, kind: str, version: str) -> _Key:
        return _Key(task, kind, version, self._rules.basis(self._definition(task)))

    def _refuse_self_marking(self, version: str, settled_by: str) -> None:
        if not settled_by.strip() or settled_by in (version, self._costly_model):
            raise ValueError("a case must be settled by somebody other than the two models")

    def _works(self, key: _Key) -> bool:
        record = self._records.get(key)
        return not self.unavailable and record is not None and self._state(record) == "working"

    def _state(self, record: dict) -> str:
        if record["state"] != "working":
            return record["state"]
        if self._now() - record["passed_at"] > self._rules.good_for_days * _DAY:
            return "expired"
        return "paused" if len(record["waiting"]) >= self._rules.max_waiting else "working"

    def _standing(self, key: _Key) -> Standing:
        record = self._records[key]
        results = record["seen"].values()
        return Standing(
            state=self._state(record),
            right=sum(result is True for result in results),
            total=sum(result is not None for result in results),
            unknown=sum(result is None for result in results),
            mistakes=tuple(case for case, result in record["seen"].items() if result is False),
            waiting=dict(record["waiting"]),
            tries=self._tries.get((key.task, key.kind), 0),
        )

    def _wait(self, request_id: str, waiting: Waiting) -> None:
        key = self._answers.get(request_id)
        if key not in self._records:
            return  # Nothing was ever earned here, so there is nothing to pause.
        try:
            self._must_save(key, "waits", case_id=request_id, **waiting._asdict())
        except (OSError, ValueError):
            pass  # The costly answer still goes out, marked as degraded.

    def _check(self, key: _Key, case_id: str, right: bool, settled_by: str) -> Standing:
        self._refuse_self_marking(key.version, settled_by)
        self._must_save(key, "check", case_id=case_id, right=right, settled_by=settled_by)
        return self._standing(key)

    def _catch_up(self) -> None:
        """Take in what other processes wrote, or stop trusting the record."""
        if self._owes_warning:
            self._warn_others()
        try:
            if not self.unavailable and self._ledger.has_news():
                with self._turn():
                    pass
        except (OSError, ValueError):
            self.unavailable = True
            logger.exception("The stand-in's record failed, so nothing counts as earned")

    def _warn_others(self) -> None:
        """Mark the record as missing a result, now or as soon as the disk lets us."""
        try:
            self._ledger.leave_open()
            self._owes_warning = False
        except OSError:
            self._owes_warning = True
            logger.exception("The stand-in's record can't be marked as missing a result; trying again later")

    @contextmanager
    def _turn(self) -> Iterator[None]:
        if self.unavailable:
            raise OSError("the stand-in's record failed earlier; repair it and restart")
        ready = False
        try:
            with self._ledger.turn() as new:
                try:
                    for entry in new:
                        self._apply(entry)
                except (KeyError, TypeError) as error:
                    raise ValueError("the stand-in's record has a line that doesn't fit") from error
                ready = True
                yield
        finally:
            self.unavailable = self.unavailable or not ready

    def _save(self, key: _Key, event: str, undo: bool = False, **details: object) -> None:
        entry = {"event": event, "at": self._now(), **key._asdict(), "in_front": self._rules.in_front, **details}
        self._ledger.add(entry, undo)
        self._apply(entry)

    def _must_save(self, key: _Key, event: str, **details: object) -> None:
        """Save it, or leave the record open so that no process trusts it again."""
        try:
            with self._turn():
                self._save(key, event, **details)
        except (OSError, ValueError):
            self.unavailable = True
            # The case itself may hold somebody's message, so it stays out of the log.
            kept = {name: details[name] for name in ("case_id", "right", "settled_by") if name in details}
            logger.exception("Nothing counts as earned now. Not saved: %s", json.dumps([event, key, kept]))
            self._warn_others()
            raise

    def _apply(self, entry: dict) -> None:
        key = _Key(entry["task"], entry["kind"], entry["version"], entry["basis"])
        record = self._records.setdefault(
            key, {"state": "unproven", "passed_at": 0.0, "seen": {}, "waiting": {}}
        )
        match entry["event"]:
            case "exam":
                tries = self._tries.get((key.task, key.kind), 0) + 1
                if entry["attempt"] != tries or record["seen"].keys() & entry["cases"].keys():
                    raise ValueError("an exam was repeated or is out of order")
                self._tries[(key.task, key.kind)] = tries
                record["seen"].update(entry["cases"])
                record["state"] = "working" if entry["passed"] else "unproven"
                record["passed_at"] = entry["at"]
            case "check":
                record["waiting"].pop(entry["case_id"], None)
                # A mistake stays a mistake if the same case is settled again.
                if record["seen"].get(entry["case_id"]) is not False:
                    record["seen"][entry["case_id"]] = entry["right"]
                if entry["right"] is not True and record["state"] == "working":
                    record["state"] = "withdrawn"
            case "waits":
                record["waiting"][entry["case_id"]] = Waiting(entry["request"], entry["stand_in"], entry["costly"])
            case other:
                raise ValueError(f"unknown event {other}")
