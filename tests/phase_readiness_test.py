"""Readiness explanations for frozen snapshots (PACT:fb2bb1:phase_manager)."""

from random import Random

import pytest

from src.phase_manager import (
    Phase,
    PhaseMetrics,
    PhaseThresholds,
    TransitionTrigger,
    TrendDirection,
    compute_phase,
)


def reproduction_thresholds():
    return PhaseThresholds(
        phase1_to_phase2_example_count=5,
        emergency_threshold=0.20,
        coaching_trigger=0.50,
        phase2_to_phase3_correlation=0.80,
        sustained_windows=3,
    )


def assert_missing_prerequisite_reason(result):
    # Correlation is high, but missing prerequisites block promotion.
    assert result.phase == Phase.REMOTE_ONLY
    assert result.trigger not in {
        TransitionTrigger.EXAMPLE_COUNT_AND_MODEL_READY,
        TransitionTrigger.CORRELATION_BELOW_EMERGENCY_THRESHOLD,
        TransitionTrigger.CORRELATION_BELOW_COACHING_TRIGGER,
        TransitionTrigger.SUSTAINED_CORRELATION_ABOVE_THRESHOLD,
    }


def test_unavailable_model_cannot_be_reported_ready():
    metrics = PhaseMetrics(
        task_id="synthetic-unavailable",
        example_count=5,
        rolling_correlation=0.80,
        local_model_available=False,
        consecutive_windows_above_threshold=3,
        trend_direction=TrendDirection.STABLE,
    )

    result = compute_phase(metrics, reproduction_thresholds())

    assert_missing_prerequisite_reason(result)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize(
    "thresholds",
    [
        reproduction_thresholds(),
        PhaseThresholds(
            phase1_to_phase2_example_count=10,
            emergency_threshold=0.30,
            coaching_trigger=0.50,
            phase2_to_phase3_correlation=0.80,
            sustained_windows=3,
            cooldown_windows=2,
        ),
    ],
    ids=["reproduction", "phase-manager-defaults"],
)
def test_prerequisites_in_both_orders(seed, thresholds):
    rng = Random(seed)
    minimum = thresholds.phase1_to_phase2_example_count
    windows = thresholds.sustained_windows
    cases = [
        ("unavailable", minimum, False, windows, Phase.REMOTE_ONLY),
        ("one-short", minimum - 1, True, windows, Phase.REMOTE_ONLY),
        ("both-missing", minimum - 1, False, windows, Phase.REMOTE_ONLY),
        ("ready", minimum, True, windows - 1, Phase.COACHING),
        ("sustained", minimum, True, windows, Phase.AUTONOMOUS),
    ]
    rng.shuffle(cases)
    snapshots = tuple(
        (
            name,
            PhaseMetrics(
                task_id="synthetic-readiness",
                example_count=count,
                rolling_correlation=rng.uniform(thresholds.phase2_to_phase3_correlation, 1.0),
                local_model_available=available,
                consecutive_windows_above_threshold=streak,
                trend_direction=TrendDirection.STABLE,
            ),
        )
        for name, count, available, streak, _ in cases
    )

    forward = {name: compute_phase(metrics, thresholds) for name, metrics in snapshots}
    backward = {
        name: compute_phase(metrics, thresholds) for name, metrics in reversed(snapshots)
    }

    assert forward == backward
    assert {name: result.phase for name, result in forward.items()} == {
        name: expected for name, _, _, _, expected in cases
    }
    assert forward["sustained"].trigger == TransitionTrigger.SUSTAINED_CORRELATION_ABOVE_THRESHOLD
    assert forward["ready"].trigger == TransitionTrigger.EXAMPLE_COUNT_AND_MODEL_READY
    for name, _, _, _, expected in cases:
        if expected == Phase.REMOTE_ONLY:
            assert_missing_prerequisite_reason(forward[name])
