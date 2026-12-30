"""Audit history must survive edits to public snapshots (PACT:fb2bb1:phase_manager)."""

from concurrent.futures import ThreadPoolExecutor
from random import Random

import pytest

from apprentice.phase_manager import (
    Phase,
    PhaseManager,
    PhaseMetrics,
    PhaseThresholds,
    PhaseTransition,
    TaskPhaseState,
    TransitionTrigger,
    TrendDirection,
)


class FixedClock:
    def now(self) -> str:
        return "2025-01-01T00:00:00Z"


@pytest.fixture
def thresholds():
    return PhaseThresholds(
        phase1_to_phase2_example_count=2,
        phase2_to_phase3_correlation=0.8,
        coaching_trigger=0.5,
        emergency_threshold=0.2,
        sustained_windows=2,
        cooldown_windows=1,
    )


def metrics(task, correlation=0.7, windows=0):
    return PhaseMetrics(
        task_id=task,
        example_count=2,
        rolling_correlation=correlation,
        local_model_available=True,
        consecutive_windows_above_threshold=windows,
        trend_direction=TrendDirection.STABLE,
    )


def test_clearing_state_history_preserves_coaching_event(thresholds):
    manager = PhaseManager(FixedClock())
    sample = metrics("A")
    expected = PhaseTransition(
        task_id="A",
        from_phase=Phase.REMOTE_ONLY,
        to_phase=Phase.COACHING,
        trigger=TransitionTrigger.INITIAL_ASSIGNMENT,
        timestamp=FixedClock().now(),
        metrics_snapshot=sample,
    )
    assert manager.evaluate(sample, thresholds).transition == expected
    state = manager.get_task_state("A")
    assert state is not None
    state.transition_history.clear()
    assert manager.get_task_phase("A") == Phase.COACHING
    assert manager.get_transition_history("A") == [expected]


def test_snapshot_matches_history_during_promotion(thresholds, monkeypatch):
    manager = PhaseManager(FixedClock())
    first = manager.evaluate(metrics("A"), thresholds).transition
    manager.evaluate(metrics("A"), thresholds)
    before = manager.get_task_state("A")
    original_copy = TaskPhaseState.model_copy
    promoted = metrics("A", 0.9, 2)

    with ThreadPoolExecutor(max_workers=1) as worker:
        def promote_during_copy(state, **kwargs):
            promotion = worker.submit(manager.evaluate, promoted, thresholds)
            promotion.result(timeout=5)
            return original_copy(state, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(TaskPhaseState, "model_copy", promote_during_copy)
            snapshot = manager.get_task_state("A")

    after = manager.get_task_state("A")
    assert after.current_phase == Phase.AUTONOMOUS
    expected = PhaseTransition(
        task_id="A",
        from_phase=Phase.COACHING,
        to_phase=Phase.AUTONOMOUS,
        trigger=TransitionTrigger.SUSTAINED_CORRELATION_ABOVE_THRESHOLD,
        timestamp=FixedClock().now(),
        metrics_snapshot=promoted,
    )
    assert after.transition_history == [first, expected]
    assert snapshot in (before, after)


def replay(samples, thresholds):
    """Rebuild one task since its last reset without exposing state to edits."""
    fresh = PhaseManager(FixedClock())
    events = []
    result = None
    for sample in samples:
        result = fresh.evaluate(sample, thresholds)
        if result.transition is not None:
            events.append(result.transition)
    return fresh, events, result


@pytest.mark.parametrize("seed", range(10))
def test_seeded_history_isolation(seed, thresholds):
    rng = Random(seed)
    manager = PhaseManager(FixedClock())
    inputs = {"A": [], "B": [], "unseen": []}
    failures = []

    # Collect mismatches so the first lost event cannot truncate a seed.
    def check(label, actual, expected):
        if actual != expected:
            failures.append(f"step {step}, {task}, {label}: expected {expected!r}, got {actual!r}")

    marker = PhaseManager(FixedClock()).evaluate(metrics("marker"), thresholds).transition
    assert marker is not None
    for step in range(1, 51):
        target, other = rng.choice((("A", "B"), ("B", "A")))
        samples = inputs[target]
        resetting = rng.randrange(6) == 0
        task = target
        if resetting:
            check("reset", manager.reset_task(target), bool(samples))
            samples.clear()
            check("second reset", manager.reset_task(target), False)
        else:
            correlation, windows = rng.choice(((0.7, 0), (0.9, 2), (0.1, 0), (0.4, 0)))
            samples.append(metrics(target, correlation, windows))
            result = manager.evaluate(samples[-1], thresholds)

        for task in (target, other, "unseen"):
            fresh, events, last = replay(inputs[task], thresholds)
            if task == target and not resetting:
                check("evaluation", result, last)
            expected_state = fresh.get_task_state(task)
            check("phase", manager.get_task_phase(task), fresh.get_task_phase(task))
            check("state", manager.get_task_state(task), expected_state)
            history = manager.get_transition_history(task)
            check("history", history, events)
            history.clear()
            history.append(marker)
            check("after list edit", manager.get_transition_history(task), events)

            if task == target:
                snapshot = manager.get_task_state(task)
                if snapshot is not None:
                    if snapshot.transition_history:
                        snapshot.transition_history.clear()
                    else:
                        snapshot.transition_history.append(marker)
            check("after snapshot edit", manager.get_transition_history(task), events)
            check("stored state", manager.get_task_state(task), expected_state)

    assert not failures, f"seed {seed}, {len(failures)} mismatches; first: {failures[0]}"
