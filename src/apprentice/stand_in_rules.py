"""What a stand-in must show, and how its record reads."""

import hashlib
import json
from collections.abc import Mapping
from typing import NamedTuple, Optional

from pydantic import BaseModel, ConfigDict, Field

_PACT_KEY = "PACT:stand_in_rules"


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
    # The input field that names the kind of request, when the caller knows it.
    # A request without it always goes to the costly model.
    request_field: Optional[str] = None
    # The field of a JSON answer that names its kind. The stand-in then sorts
    # its own requests, so exam it on a fair draw of everything that arrives. A
    # strange request that it takes for billing is then a mistake in billing.
    # With both fields each pair is a kind. With neither, a task is one kind.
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

    def kind_of(
        self, answer: str, request: Mapping[str, object], definition: Mapping[str, object]
    ) -> Optional[str]:
        """Return the kind, or None when the answer or the request doesn't fit."""
        named: list[object] = []
        if self.request_field is not None:
            named.append(request.get(self.request_field))
        if self.kind_field is not None or self.match_fields:
            try:
                value = json.loads(answer)
            except ValueError:
                return None
            needed = [*definition.get("output", ()), *self.match_fields]
            if not isinstance(value, dict) or any(value.get(field) is None for field in needed):
                return None
            if self.kind_field is not None:
                named.append(value.get(self.kind_field))
        if not answer.strip() or not all(isinstance(name, str) and name.strip() for name in named):
            return None
        return " / ".join(str(name) for name in named) or "all"

    def compared(self, answer: str) -> object:
        """Return the part of an answer that has to be the same in both."""
        try:
            value = json.loads(answer)
        except ValueError:
            return answer.strip()
        if self.match_fields and isinstance(value, dict):
            return [value.get(field) for field in self.match_fields]
        return value

    def basis(self, definition: Mapping[str, object]) -> str:
        """Fingerprint what was asked and what counted as a pass. How often it
        is checked may change without a new exam, so that stays out."""
        rules = self.model_dump(
            include={"mark", "risk", "request_field", "kind_field", "match_fields", "in_front"}
        )
        text = json.dumps([definition, rules], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:16]


class ExamCase(NamedTuple):
    """One held-back case, with the stand-in's own answer to it."""

    case_id: str
    answer: str
    right: Optional[bool]  # None when nobody could settle it.
    request: Mapping[str, object] = {}  # Needed only with `request_field`.


class Waiting(NamedTuple):
    """One live answer that somebody has to settle, as the models saw it."""

    request: str
    stand_in: str
    costly: Optional[str]  # None when the costly model couldn't answer.


class Standing(NamedTuple):
    """How a stand-in does on one kind of request."""

    state: str  # unproven, working, paused, expired or withdrawn
    right: int
    total: int
    unknown: int
    mistakes: tuple[str, ...]
    waiting: dict[str, Waiting]
    tries: int
