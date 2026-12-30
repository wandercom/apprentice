"""Compute task phases and record transitions with cooldown enforcement."""

import logging
import math
from enum import Enum
from threading import Lock
from typing import Protocol

from pydantic import BaseModel, Field, model_validator, ConfigDict

_PACT_KEY = "PACT:fb2bb1:phase_manager"
logger = logging.getLogger(__name__)


class PactFormatter(logging.Formatter):
    """Formatter that injects the PACT log key into every record."""

    def format(self, record):
        record.pact_key = _PACT_KEY
        return super().format(record)


def _log(level: str, msg: str, **kwargs) -> None:
    getattr(logger, level)(f"[{_PACT_KEY}] {msg}", **kwargs)


class Phase(str, Enum):
    REMOTE_ONLY = "REMOTE_ONLY"
    COACHING = "COACHING"
    AUTONOMOUS = "AUTONOMOUS"

    @property
    def level(self) -> int:
        return {Phase.REMOTE_ONLY: 1, Phase.COACHING: 2, Phase.AUTONOMOUS: 3}[self]


class TrendDirection(str, Enum):
    IMPROVING = "IMPROVING"
    STABLE = "STABLE"
    DEGRADING = "DEGRADING"


class TransitionTrigger(str, Enum):
    EXAMPLE_COUNT_AND_MODEL_READY = "EXAMPLE_COUNT_AND_MODEL_READY"
    SUSTAINED_CORRELATION_ABOVE_THRESHOLD = "SUSTAINED_CORRELATION_ABOVE_THRESHOLD"
    CORRELATION_BELOW_COACHING_TRIGGER = "CORRELATION_BELOW_COACHING_TRIGGER"
    CORRELATION_BELOW_EMERGENCY_THRESHOLD = "CORRELATION_BELOW_EMERGENCY_THRESHOLD"
    INITIAL_ASSIGNMENT = "INITIAL_ASSIGNMENT"


class Clock(Protocol):
    def now(self) -> str:
        ...


class PhaseThresholds(BaseModel):
    model_config = ConfigDict(frozen=True)

    phase1_to_phase2_example_count: int = Field(ge=1)
    phase2_to_phase3_correlation: float = Field(gt=0.0, le=1.0)
    coaching_trigger: float = Field(gt=0.0, lt=1.0)
    emergency_threshold: float = Field(ge=0.0, lt=1.0)
    sustained_windows: int = Field(default=3, ge=1)
    cooldown_windows: int = Field(default=0, ge=0)

    @model_validator(mode='after')
    def validate_threshold_ordering(self):
        validate_thresholds(self)
        return self


class PhaseMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    task_id: str = Field(min_length=1)
    example_count: int = Field(ge=0)
    rolling_correlation: float
    local_model_available: bool
    consecutive_windows_above_threshold: int = Field(ge=0)
    trend_direction: TrendDirection


class PhaseTransition(BaseModel):
    model_config = ConfigDict(frozen=True)

    task_id: str
    from_phase: Phase
    to_phase: Phase
    trigger: TransitionTrigger
    timestamp: str = Field(pattern=r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}')
    metrics_snapshot: PhaseMetrics


class PhaseComputationResult(BaseModel):
    phase: Phase
    trigger: TransitionTrigger


class TaskPhaseState(BaseModel):
    task_id: str
    current_phase: Phase
    windows_since_last_transition: int = Field(ge=0)
    transition_history: list['PhaseTransition'] = Field(default_factory=list)


class EvaluateResult(BaseModel):
    current_phase: Phase
    transition: 'PhaseTransition | None'
    cooldown_active: bool


class TaskPhaseStateMap(BaseModel):
    states: dict[str, TaskPhaseState] = Field(default_factory=dict)


PhaseTransitionList = list[PhaseTransition]
OptionalPhaseTransition = PhaseTransition | None
OptionalTaskPhaseState = TaskPhaseState | None


def compute_phase(metrics: PhaseMetrics, thresholds: PhaseThresholds) -> PhaseComputationResult:
    """Compute a candidate phase independently of history and cooldown."""
    if math.isnan(metrics.rolling_correlation):
        raise ValueError(
            "rolling_correlation must be a valid float, not NaN. Caller must handle insufficient data before invoking compute_phase."
        )

    triggers = TransitionTrigger
    if metrics.rolling_correlation < thresholds.emergency_threshold:
        phase, trigger = Phase.REMOTE_ONLY, triggers.CORRELATION_BELOW_EMERGENCY_THRESHOLD
    elif not metrics.local_model_available or metrics.example_count < thresholds.phase1_to_phase2_example_count:
        phase, trigger = Phase.REMOTE_ONLY, triggers.EXAMPLE_COUNT_AND_MODEL_READY
    elif metrics.rolling_correlation < thresholds.coaching_trigger:
        phase, trigger = Phase.COACHING, triggers.CORRELATION_BELOW_COACHING_TRIGGER
    elif metrics.consecutive_windows_above_threshold >= thresholds.sustained_windows:
        phase, trigger = Phase.AUTONOMOUS, triggers.SUSTAINED_CORRELATION_ABOVE_THRESHOLD
    else:
        phase, trigger = Phase.COACHING, triggers.EXAMPLE_COUNT_AND_MODEL_READY
    return PhaseComputationResult(phase=phase, trigger=trigger)


def validate_thresholds(thresholds: PhaseThresholds) -> PhaseThresholds:
    """Check threshold ordering and window bounds."""
    if not (thresholds.emergency_threshold < thresholds.coaching_trigger < thresholds.phase2_to_phase3_correlation):
        raise ValueError(
            f"PhaseThresholds invariant violated: must have emergency_threshold < coaching_trigger < phase2_to_phase3_correlation. "
            f"Got emergency_threshold={thresholds.emergency_threshold}, coaching_trigger={thresholds.coaching_trigger}, "
            f"phase2_to_phase3_correlation={thresholds.phase2_to_phase3_correlation}"
        )

    if thresholds.phase1_to_phase2_example_count < 1:
        raise ValueError("phase1_to_phase2_example_count must be at least 1")

    if thresholds.sustained_windows < 1:
        raise ValueError("sustained_windows must be at least 1")

    if thresholds.cooldown_windows < 0:
        raise ValueError("cooldown_windows must be non-negative")

    return thresholds


class PhaseManager:

    def __init__(self, clock: Clock):
        self._clock = clock
        self._lock = Lock()
        self._task_states: dict[str, TaskPhaseState] = {}

    def evaluate(self, metrics: PhaseMetrics, thresholds: PhaseThresholds) -> EvaluateResult:
        """Record a phase change unless a previous transition is still cooling down."""
        if math.isnan(metrics.rolling_correlation):
            raise ValueError("rolling_correlation must not be NaN. Caller must handle insufficient data.")

        try:
            timestamp = self._clock.now()
        except Exception as e:
            raise RuntimeError("Clock dependency failed to provide valid ISO 8601 timestamp.") from e

        candidate = compute_phase(metrics, thresholds)
        task_id = metrics.task_id
        with self._lock:
            state = self._task_states.get(task_id)
            if state is None:
                state = TaskPhaseState(task_id=task_id, current_phase=Phase.REMOTE_ONLY, windows_since_last_transition=0)

            changed = candidate.phase != state.current_phase
            cooldown = (
                changed and bool(state.transition_history)
                and state.windows_since_last_transition < thresholds.cooldown_windows
            )
            event = None
            if changed and not cooldown:
                trigger = candidate.trigger if state.transition_history else TransitionTrigger.INITIAL_ASSIGNMENT
                event = PhaseTransition(
                    task_id=task_id,
                    from_phase=state.current_phase,
                    to_phase=candidate.phase,
                    trigger=trigger,
                    timestamp=timestamp,
                    metrics_snapshot=metrics,
                )
                # Publish phase and history together. Readers may still hold the previous state.
                state = TaskPhaseState(
                    task_id=task_id,
                    current_phase=candidate.phase,
                    windows_since_last_transition=0,
                    transition_history=[*state.transition_history, event],
                )
            else:
                state.windows_since_last_transition += 1
            self._task_states[task_id] = state

        if event:
            _log("info", f"Phase transition for task {task_id}: {event.from_phase.value} → "
                 f"{event.to_phase.value} (trigger: {trigger.value})")
        return EvaluateResult(current_phase=state.current_phase, transition=event, cooldown_active=cooldown)

    def _lookup(self, task_id: str) -> OptionalTaskPhaseState:
        if not task_id:
            raise ValueError("task_id must be a non-empty string.")
        return self._task_states.get(task_id)

    def get_task_phase(self, task_id: str) -> Phase:
        state = self._lookup(task_id)
        return state.current_phase if state else Phase.REMOTE_ONLY

    def get_task_state(self, task_id: str) -> OptionalTaskPhaseState:
        """Return a snapshot with its own history list, or None for an unseen task."""
        state = self._lookup(task_id)
        if state is None:
            return None
        return state.model_copy(update={"transition_history": state.transition_history.copy()})

    def get_transition_history(self, task_id: str) -> PhaseTransitionList:
        """Returns the complete ordered list of PhaseTransition audit events for a given task."""
        state = self._lookup(task_id)
        return state.transition_history.copy() if state else []

    def reset_task(self, task_id: str) -> bool:
        if not task_id:
            raise ValueError("task_id must be a non-empty string.")
        with self._lock:
            if self._task_states.pop(task_id, None) is None:
                return False
        _log("info", f"Reset task state for task {task_id}")
        return True


_global_manager: PhaseManager | None = None


def _get_global_manager() -> PhaseManager:
    global _global_manager
    if _global_manager is None:
        from datetime import datetime, timezone

        class SystemClock:
            def now(self) -> str:
                return datetime.now(timezone.utc).isoformat()

        _global_manager = PhaseManager(clock=SystemClock())
    return _global_manager


def evaluate(metrics: PhaseMetrics, thresholds: PhaseThresholds) -> EvaluateResult:
    return _get_global_manager().evaluate(metrics, thresholds)


def get_task_phase(task_id: str) -> Phase:
    return _get_global_manager().get_task_phase(task_id)


def get_task_state(task_id: str) -> OptionalTaskPhaseState:
    return _get_global_manager().get_task_state(task_id)


def get_transition_history(task_id: str) -> PhaseTransitionList:
    return _get_global_manager().get_transition_history(task_id)


def reset_task(task_id: str) -> bool:
    return _get_global_manager().reset_task(task_id)


__all__ = [
    "Phase", "TrendDirection", "TransitionTrigger", "PhaseThresholds", "PhaseMetrics",
    "PhaseTransition", "PhaseComputationResult", "TaskPhaseState", "PhaseTransitionList",
    "EvaluateResult", "OptionalPhaseTransition", "OptionalTaskPhaseState", "TaskPhaseStateMap",
    "Clock", "PhaseManager", "compute_phase", "evaluate", "get_task_phase", "get_task_state",
    "get_transition_history", "reset_task", "validate_thresholds",
]
