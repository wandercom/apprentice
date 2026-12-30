"""Offline snapshot checks for correlation histories."""

from random import Random

import pytest

from apprentice.report_generator.models import CorrelationHistory, CorrelationWindow


def make_window(day, samples, score, agreement):
    return CorrelationWindow(
        task_type="radish",
        window_start=f"2040-04-{day:02d}",
        window_end=f"2040-04-{day + 1:02d}",
        sample_count=samples,
        correlation_score=score,
        local_agreement_rate=agreement,
    )


@pytest.mark.parametrize("seed", range(10))
def test_history_round_trips(seed):
    rng = Random(seed)
    for action in range(50):
        day = rng.randint(1, 25)
        score = rng.choice([-1.0, 0.0, 1.0, rng.uniform(-1, 1)])
        agreement = rng.choice([0.0, 1.0, rng.random()])
        match action % 5:
            case 0:
                windows = []
            case 1:
                windows = [make_window(day, 1, -1.0, 0.0)]
            case 2:
                windows = [make_window(day, 0, 0.0, 0.0)]
            case 3:
                # Tied measurements supplied out of chronological order.
                windows = [make_window(day + offset, 2, score, agreement) for offset in (2, 0, 1)]
            case 4:
                windows = [
                    make_window(day, rng.randint(1, 100), score, agreement),
                    make_window(day + 1, 1, 1.0, 1.0),
                ]

        expected = tuple(windows)
        history = CorrelationHistory(
            task_type="radish",
            windows_requested=3,
            windows_available=len(windows),
            windows=windows,
        )
        restored = CorrelationHistory.model_validate_json(history.model_dump_json())
        assert restored == history
        for snapshot in (history, restored):
            assert snapshot.windows_available == len(snapshot.windows) == len(expected)
            assert tuple(snapshot.windows) == expected


class StaleWindowCount(AssertionError):
    """Both snapshots retain the appended window but still report zero."""


@pytest.mark.xfail(
    strict=True,
    raises=StaleWindowCount,
    reason="Appending to a frozen history leaves windows_available stale, even after JSON reconstruction",
)
def test_frozen_history_resists_append():
    history = CorrelationHistory(
        task_type="radish",
        windows_requested=1,
        windows_available=0,
        windows=[],
    )
    window = make_window(2, 1, -1.0, 0.0)
    try:
        history.windows.append(window)
    except (AttributeError, TypeError):
        # An immutable collection may omit append or reject the operation.
        pass

    before = (history.windows_available, tuple(history.windows))
    restored = CorrelationHistory.model_validate_json(history.model_dump_json())
    after = (restored.windows_available, tuple(restored.windows))
    if before == after == (0, (window,)):
        raise StaleWindowCount(before, after)
    assert before == after == (0, ())
