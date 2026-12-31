import logging
import math
from enum import Enum
from threading import RLock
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
    """Log with PACT key embedded for production traceability."""
    getattr(logger, level)(f"[{_PACT_KEY}] {msg}", **kwargs)


class Phase(str, Enum):
    """Quality-based operational phase derived from confidence metrics."""
    REMOTE_ONLY = "REMOTE_ONLY"
    COACHING = "COACHING"
    AUTONOMOUS = "AUTONOMOUS"

    @property
    def level(self) -> int:
        """Explicit ordering: REMOTE_ONLY=1, COACHING=2, AUTONOMOUS=3."""
        return {Phase.REMOTE_ONLY: 1, Phase.COACHING: 2, Phase.AUTONOMOUS: 3}[self]


class TrendDirection(str, Enum):
    """Direction of the rolling correlation trend over consecutive evaluation windows."""
    IMPROVING = "IMPROVING"
    STABLE = "STABLE"
    DEGRADING = "DEGRADING"


class TransitionTrigger(str, Enum):
    """Structured reason for a phase transition, used in audit events."""
    EXAMPLE_COUNT_AND_MODEL_READY = "EXAMPLE_COUNT_AND_MODEL_READY"
    INSUFFICIENT_EXAMPLES_OR_MODEL_UNAVAILABLE = "INSUFFICIENT_EXAMPLES_OR_MODEL_UNAVAILABLE"
    SUSTAINED_CORRELATION_ABOVE_THRESHOLD = "SUSTAINED_CORRELATION_ABOVE_THRESHOLD"
    CORRELATION_BELOW_COACHING_TRIGGER = "CORRELATION_BELOW_COACHING_TRIGGER"
    CORRELATION_BELOW_EMERGENCY_THRESHOLD = "CORRELATION_BELOW_EMERGENCY_THRESHOLD"
    INITIAL_ASSIGNMENT = "INITIAL_ASSIGNMENT"


class Clock(Protocol):
    """Protocol for time dependency injection."""
    def now(self) -> str:
        """Returns current time as ISO 8601 string."""
        ...


class PhaseThresholds(BaseModel):
    """Configuration model for phase transition thresholds."""
    model_config = ConfigDict(frozen=True)
    phase1_to_phase2_example_count: int = Field(ge=1)
    phase2_to_phase3_correlation: float = Field(gt=0.0, le=1.0)
    coaching_trigger: float = Field(gt=0.0, lt=1.0)
    emergency_threshold: float = Field(ge=0.0, lt=1.0)
    sustained_windows: int = Field(default=3, ge=1)
    cooldown_windows: int = Field(default=0, ge=0)

    @model_validator(mode='after')
    def validate_threshold_ordering(self):
        """Enforce invariant: emergency_threshold < coaching_trigger < phase2_to_phase3_correlation."""
        if not (self.emergency_threshold < self.coaching_trigger < self.phase2_to_phase3_correlation):
            raise ValueError(
                f"PhaseThresholds invariant violated: must have emergency_threshold < coaching_trigger < phase2_to_phase3_correlation. "
                f"Got emergency_threshold={self.emergency_threshold}, coaching_trigger={self.coaching_trigger}, "
                f"phase2_to_phase3_correlation={self.phase2_to_phase3_correlation}"
            )
        return self


class PhaseMetrics(BaseModel):
    """Frozen Pydantic model containing all inputs needed to compute the current quality-based phase."""
    model_config = ConfigDict(frozen=True)
    task_id: str = Field(min_length=1)
    example_count: int = Field(ge=0)
    rolling_correlation: float
    local_model_available: bool
    consecutive_windows_above_threshold: int = Field(ge=0)
    trend_direction: TrendDirection


class PhaseTransition(BaseModel):
    """Frozen Pydantic model representing an audit event for a phase transition."""
    model_config = ConfigDict(frozen=True)
    task_id: str
    from_phase: Phase
    to_phase: Phase
    trigger: TransitionTrigger
    timestamp: str = Field(pattern=r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}')
    metrics_snapshot: PhaseMetrics


class PhaseComputationResult(BaseModel):
    """Result of the pure phase computation."""
    phase: Phase
    trigger: TransitionTrigger


class TaskPhaseState(BaseModel):
    """Per-task mutable state tracked by the PhaseManager."""
    task_id: str
    current_phase: Phase
    windows_since_last_transition: int = Field(ge=0)
    transition_history: list['PhaseTransition'] = Field(default_factory=list)


class EvaluateResult(BaseModel):
    """Result of evaluating a task's metrics through the PhaseManager."""
    current_phase: Phase
    transition: 'PhaseTransition | None'
    cooldown_active: bool


class TaskPhaseStateMap(BaseModel):
    """Dictionary-like container mapping task_id strings to their TaskPhaseState."""
    states: dict[str, TaskPhaseState] = Field(default_factory=dict)


PhaseTransitionList = list[PhaseTransition]
OptionalPhaseTransition = PhaseTransition | None
OptionalTaskPhaseState = TaskPhaseState | None


def compute_phase(metrics: PhaseMetrics, thresholds: PhaseThresholds) -> PhaseComputationResult:
    """Emergency takes priority. Missing examples or an unavailable model force REMOTE_ONLY.
    Otherwise, coaching correlation and sustained windows determine the phase.
    """
    if math.isnan(metrics.rolling_correlation):
        raise ValueError(
            "rolling_correlation must be a valid float, not NaN. Caller must handle insufficient data before invoking compute_phase."
        )
    if metrics.rolling_correlation < thresholds.emergency_threshold:
        return PhaseComputationResult(
            phase=Phase.REMOTE_ONLY,
            trigger=TransitionTrigger.CORRELATION_BELOW_EMERGENCY_THRESHOLD,
        )
    if metrics.example_count < thresholds.phase1_to_phase2_example_count or not metrics.local_model_available:
        return PhaseComputationResult(
            phase=Phase.REMOTE_ONLY,
            trigger=TransitionTrigger.INSUFFICIENT_EXAMPLES_OR_MODEL_UNAVAILABLE,
        )
    if metrics.rolling_correlation < thresholds.coaching_trigger:
        return PhaseComputationResult(phase=Phase.COACHING, trigger=TransitionTrigger.CORRELATION_BELOW_COACHING_TRIGGER)
    if metrics.consecutive_windows_above_threshold >= thresholds.sustained_windows:
        return PhaseComputationResult(
            phase=Phase.AUTONOMOUS,
            trigger=TransitionTrigger.SUSTAINED_CORRELATION_ABOVE_THRESHOLD,
        )
    return PhaseComputationResult(phase=Phase.COACHING, trigger=TransitionTrigger.EXAMPLE_COUNT_AND_MODEL_READY)


def validate_thresholds(thresholds: PhaseThresholds) -> PhaseThresholds:
    """Recheck ordering and counts for an existing configuration."""
    thresholds.validate_threshold_ordering()
    if thresholds.phase1_to_phase2_example_count < 1:
        raise ValueError("phase1_to_phase2_example_count must be at least 1")
    if thresholds.sustained_windows < 1:
        raise ValueError("sustained_windows must be at least 1")
    if thresholds.cooldown_windows < 0:
        raise ValueError("cooldown_windows must be non-negative")
    return thresholds


class PhaseManager:
    """Stateful transition detection and phase management."""

    def __init__(self, clock: Clock):
        self._clock = clock
        # A str subclass can call back into this manager while hashing a task ID.
        self._lock = RLock()
        self._task_states: dict[str, TaskPhaseState] = {}
        self._quiet = False

    def scratch(self, task_id: str) -> "PhaseManager":
        """A copy holding this task's state, for asking "what if" without changing anything."""
        copy = PhaseManager(clock=self._clock)
        copy._quiet = True
        state = self.get_task_state(task_id)
        if state is not None:
            copy._task_states[task_id] = state
        return copy

    def adopt(self, other: "PhaseManager", task_id: str) -> None:
        """Take over this task's state from a copy that has moved on."""
        state = other.get_task_state(task_id)
        if state is not None:
            with self._lock:
                self._task_states[task_id] = state

    def evaluate(
        self,
        metrics: PhaseMetrics,
        thresholds: PhaseThresholds,
        *,
        new_evidence: bool = True,
        hold_demotions: bool = True,
    ) -> EvaluateResult:
        """Apply cooldown and record any change in the computed phase.

        Cooldown counts evaluations that bring new evidence. With new_evidence
        false, a call can look at the phase as often as it likes and never wear the
        cooldown down. With hold_demotions false, cooldown holds only promotions.
        """
        if math.isnan(metrics.rolling_correlation):
            raise ValueError("rolling_correlation must not be NaN. Caller must handle insufficient data.")
        try:
            timestamp = self._clock.now()
        except Exception as e:
            raise RuntimeError("Clock dependency failed to provide valid ISO 8601 timestamp.") from e
        # Keep caller-specific attributes (such as private locks) out of audit events.
        metrics = PhaseMetrics(**{name: getattr(metrics, name) for name in PhaseMetrics.model_fields})
        computed = compute_phase(metrics, thresholds)
        task_id = metrics.task_id
        with self._lock:
            state = self._task_states.get(task_id)
            if state is None:
                state = TaskPhaseState(task_id=task_id, current_phase=Phase.REMOTE_ONLY, windows_since_last_transition=0)
            old_phase = state.current_phase
            changed = computed.phase != old_phase
            demoted = computed.phase.level < old_phase.level
            # Without new evidence, the answer is the one the last evidence gave.
            elapsed = state.windows_since_last_transition
            if not new_evidence:
                elapsed = max(0, elapsed - 1)
            cooldown_active = (
                changed and bool(state.transition_history)
                and (hold_demotions or not demoted)
                and elapsed < thresholds.cooldown_windows
            )
            event = None
            if changed and not cooldown_active:
                trigger = computed.trigger if state.transition_history else TransitionTrigger.INITIAL_ASSIGNMENT
                event = PhaseTransition(
                    task_id=task_id, from_phase=old_phase, to_phase=computed.phase,
                    trigger=trigger, timestamp=timestamp, metrics_snapshot=metrics,
                )
                state.transition_history.append(event.model_copy(deep=True))
                state.current_phase = computed.phase
                state.windows_since_last_transition = 0
            elif new_evidence:
                state.windows_since_last_transition += 1
            self._task_states[task_id] = state
            result = EvaluateResult(current_phase=state.current_phase, transition=event, cooldown_active=cooldown_active)
        if event is not None and not self._quiet:
            _log(
                "info",
                f"Phase transition for task {task_id}: {old_phase.value} → {event.to_phase.value} (trigger: {event.trigger.value})",
            )
        return result

    def get_task_phase(self, task_id: str) -> Phase:
        with self._lock:
            state = self._lookup_state(task_id)
            return state.current_phase if state else Phase.REMOTE_ONLY

    def get_task_state(self, task_id: str) -> OptionalTaskPhaseState:
        with self._lock:
            state = self._lookup_state(task_id)
            return state.model_copy(deep=True) if state is not None else None

    def _lookup_state(self, task_id: str) -> OptionalTaskPhaseState:
        if not task_id:
            raise ValueError("task_id must be a non-empty string.")
        return self._task_states.get(task_id)

    def get_transition_history(self, task_id: str) -> PhaseTransitionList:
        state = self.get_task_state(task_id)
        return state.transition_history if state else []

    def reset_task(self, task_id: str) -> bool:
        with self._lock:
            if not task_id:
                raise ValueError("task_id must be a non-empty string.")
            if self._task_states.pop(task_id, None) is None:
                return False
        _log("info", f"Reset task state for task {task_id}")
        return True


_global_manager: PhaseManager | None = None


def _get_global_manager() -> PhaseManager:
    """Get or create the global PhaseManager instance."""
    global _global_manager
    if _global_manager is None:
        from datetime import datetime, timezone

        class SystemClock:
            def now(self) -> str:
                return datetime.now(timezone.utc).isoformat()
        _global_manager = PhaseManager(clock=SystemClock())
    return _global_manager


def evaluate(
    metrics: PhaseMetrics, thresholds: PhaseThresholds, *, new_evidence: bool = True, hold_demotions: bool = True,
) -> EvaluateResult:
    return _get_global_manager().evaluate(
        metrics, thresholds, new_evidence=new_evidence, hold_demotions=hold_demotions
    )


def scratch(task_id: str) -> PhaseManager:
    return _get_global_manager().scratch(task_id)


def adopt(other: PhaseManager, task_id: str) -> None:
    _get_global_manager().adopt(other, task_id)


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
