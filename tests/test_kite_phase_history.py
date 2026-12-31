"""Public phase history must survive edits to returned snapshots."""

from concurrent.futures import ThreadPoolExecutor
from random import Random
from threading import Barrier, Lock, Thread

import pytest
from pydantic import PrivateAttr

from src.phase_manager import (
    Phase,
    PhaseManager,
    PhaseMetrics,
    PhaseThresholds,
    PhaseTransition,
    TransitionTrigger,
    TrendDirection,
)


class FixedClock:
    def now(self):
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


def metrics(task="A", count=2):
    return PhaseMetrics(
        task_id=task,
        example_count=count,
        rolling_correlation=0.7,
        local_model_available=True,
        consecutive_windows_above_threshold=0,
        trend_direction=TrendDirection.STABLE,
    )


def coaching_event(task="A"):
    return PhaseTransition(
        task_id=task,
        from_phase=Phase.REMOTE_ONLY,
        to_phase=Phase.COACHING,
        trigger=TransitionTrigger.INITIAL_ASSIGNMENT,
        timestamp=FixedClock().now(),
        metrics_snapshot=metrics(task),
    )


def test_clear_snapshot_keeps_coaching_event(thresholds):
    manager = PhaseManager(FixedClock())
    manager.evaluate(metrics(), thresholds)
    manager.get_task_state("A").transition_history.clear()
    assert manager.get_transition_history("A") == [coaching_event()]
    assert manager.get_task_phase("A") == Phase.COACHING


def test_empty_snapshot_owns_its_list(thresholds):
    manager = PhaseManager(FixedClock())
    manager.evaluate(metrics(count=0), thresholds)
    state = manager.get_task_state("A")
    assert state.transition_history == []
    state.transition_history.append(coaching_event())
    assert manager.get_transition_history("A") == []


def test_recorded_event_and_metrics_are_independent(thresholds):
    manager = PhaseManager(FixedClock())
    inputs = metrics()
    result = manager.evaluate(inputs, thresholds)
    snapshot = manager.get_task_state("A")
    for event in (snapshot.transition_history[0], manager.get_transition_history("A")[0], result.transition):
        vars(event)["timestamp"] = "2025-02-01T00:00:00Z"
        vars(event.metrics_snapshot)["example_count"] = 99
        assert manager.get_transition_history("A") == [coaching_event()]
    vars(inputs)["example_count"] = 100
    assert manager.get_transition_history("A") == [coaching_event()]


def test_metrics_with_private_lock_record_one_transition(thresholds):
    class LockedMetrics(PhaseMetrics):
        _lock = PrivateAttr(default_factory=Lock)

    manager = PhaseManager(FixedClock())
    inputs = LockedMetrics(**metrics().model_dump())
    assert manager.evaluate(inputs, thresholds).transition == coaching_event()
    assert manager.evaluate(inputs, thresholds).transition is None
    assert manager.get_task_state("A").transition_history == [coaching_event()]


def test_task_id_hash_can_read_another_task():
    manager = PhaseManager(FixedClock())
    results = []

    class Key(str):
        def __hash__(self):
            assert manager.get_task_state("B") is None
            return super().__hash__()

    def read_tasks():
        for key in (Key("A"), "C", "A"):
            results.append(manager.get_task_state(key))

    worker = Thread(target=read_tasks, daemon=True)
    worker.start()
    worker.join(timeout=2)
    assert not worker.is_alive(), "Nested task lookup deadlocked"
    assert results == [None, None, None]


def test_reentrant_reset_removes_task_once(thresholds):
    manager = PhaseManager(FixedClock())
    manager.evaluate(metrics(), thresholds)
    nested_results = []

    class Key(str):
        calls = 0

        def __hash__(self):
            self.calls += 1
            if self.calls == 2:
                nested_results.append(manager.reset_task("A"))
            return super().__hash__()

    removed = manager.reset_task(Key("A"))
    assert [removed, *nested_results].count(True) == 1
    assert manager.get_task_state("A") is None
    assert manager.reset_task("A") is False


def test_concurrent_snapshot_matches_its_history(thresholds):
    manager = PhaseManager(FixedClock())
    manager.evaluate(metrics(count=0), thresholds)
    start = Barrier(2, timeout=5)

    def evaluate():
        for _ in range(50):
            start.wait()
            manager.evaluate(metrics(), thresholds)
            start.wait()

    with ThreadPoolExecutor(max_workers=1) as pool:
        writer = pool.submit(evaluate)
        for _ in range(50):
            start.wait()
            state = manager.get_task_state("A")
            start.wait()
            assert (state.current_phase, state.transition_history, state.windows_since_last_transition) in (
                (Phase.REMOTE_ONLY, [], 1),
                (Phase.COACHING, [coaching_event()], 0),
            )
            assert manager.get_transition_history("A") == [coaching_event()]
            manager.reset_task("A")
            manager.evaluate(metrics(count=0), thresholds)
        writer.result()


def replay(actions, thresholds):
    manager = PhaseManager(FixedClock())
    histories = {}
    windows = {}
    trace = []
    for task, action in actions:
        if action == "reset":
            assert manager.reset_task(task) == (task in histories)
            histories.pop(task, None)
            windows.pop(task, None)
        elif action == "edit":
            state = manager.get_task_state(task)
            if state is not None:
                state.current_phase = Phase.AUTONOMOUS
                state.windows_since_last_transition = 99
                state.transition_history[:] = [coaching_event(task)]
        else:
            history = histories.setdefault(task, [])
            elapsed = windows.get(task, 0)
            old = history[-1].to_phase if history else Phase.REMOTE_ONLY
            target = Phase.COACHING if action == 2 else Phase.REMOTE_ONLY
            blocked = bool(history) and elapsed == 0 and old != target
            event = None
            if old != target and not blocked:
                if not history:
                    event = coaching_event(task)
                else:
                    event = PhaseTransition(
                        task_id=task,
                        from_phase=old,
                        to_phase=target,
                        trigger=(
                            TransitionTrigger.EXAMPLE_COUNT_AND_MODEL_READY
                            if action == 2 else TransitionTrigger.INSUFFICIENT_EXAMPLES_OR_MODEL_UNAVAILABLE
                        ),
                        timestamp=FixedClock().now(),
                        metrics_snapshot=metrics(task, action),
                    )
                history.append(event)
            windows[task] = 0 if event else elapsed + 1
            result = manager.evaluate(metrics(task, action), thresholds)
            assert result.transition == event
            assert result.cooldown_active == blocked
            assert result.current_phase == (old if blocked else target)

        for key in ("A", "B", "unseen"):
            expected = histories.get(key, [])
            phase = expected[-1].to_phase if expected else Phase.REMOTE_ONLY
            assert manager.get_task_phase(key) == phase
            assert manager.get_transition_history(key) == expected
            state = manager.get_task_state(key)
            if key in histories:
                assert state.task_id == key
                assert state.current_phase == phase
                assert state.windows_since_last_transition == windows[key]
                assert state.transition_history == expected
            else:
                assert state is None
            trace.append(state)
    return trace


@pytest.mark.parametrize("seed", range(10))
def test_history_replay(seed, thresholds):
    rng = Random(seed)
    actions = [("B", 2), ("A", 2), ("A", "reset"), ("A", "reset")]
    actions.extend((rng.choice("AB"), rng.choice([0, 2, "edit", "reset"])) for _ in range(46))
    assert replay(actions, thresholds) == replay(actions, thresholds)
