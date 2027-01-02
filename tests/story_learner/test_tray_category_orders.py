"""Story batches must preserve category identity across shared JSONL files."""

from dataclasses import dataclass
from datetime import datetime, timezone
from random import Random
from types import SimpleNamespace

import pytest

from apprentice.data_models import Story, StoryStep
from apprentice.phase_tracking import Phase, PhaseMetrics, PhaseTracker
from apprentice.story_learner import ApprenticeStoryLearner, ExportedState
from apprentice.training_data_store import StoryCollector, StoryTrainingExample


CATEGORIES = ("bed.1", "bed1", "bed-1", "a+b", "ab")

# Fixed expectations for tray-0 through tray-49, independent of the collector.
EXPECTED_SPLITS = (
    "train", "train", "val", "train", "test", "train", "val", "train", "test", "test",
    "val", "train", "train", "train", "train", "train", "train", "train", "train", "train",
    "train", "train", "train", "test", "train", "train", "train", "test", "train", "train",
    "train", "train", "train", "train", "train", "train", "train", "train", "train", "test",
    "train", "val", "val", "train", "train", "train", "train", "test", "test", "train",
)


class GradeEvaluator:
    def evaluate_detailed(self, story):
        return SimpleNamespace(goal_completion=float(story.steps[1].context["grade"]))


def open_learner(directory):
    return ApprenticeStoryLearner(GradeEvaluator(), PhaseTracker(), StoryCollector(str(directory)))


@dataclass(frozen=True)
class Tray:
    category: str
    story_id: str
    grade: int

    @property
    def split(self):
        return EXPECTED_SPLITS[int(self.story_id.removeprefix("tray-"))]

    def write(self, learner):
        story = Story(
            story_id=self.story_id,
            story_type=self.category,
            created_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
            steps=[
                StoryStep(
                    step_id="first", task_type="select", model_used="local",
                    input_data={}, output_data={"source": self.category},
                ),
                StoryStep(
                    step_id="second", task_type="map", model_used="local",
                    input_data={"tray": self.story_id}, output_data={"grade": self.grade},
                ),
            ],
        )
        result = learner.process_story(story)
        assert result.stored and result.phase_metric_recorded
        assert result.story_type == self.category
        assert result.journey_score.goal_completion == self.grade

    def example(self):
        return StoryTrainingExample(
            self.story_id, 1, {"source": self.category}, {"tray": self.story_id}, {"grade": self.grade}
        )


def expected_metrics(rows, category=None):
    total = len(rows)
    successes = sum(row.grade for row in rows)
    rate = successes / total if total else 0.0
    streak = 0
    for row in reversed(rows):
        if not row.grade:
            break
        streak += 1
    phase = Phase.observation
    if total >= 10 and rate >= 0.8 and streak >= 5:
        phase = Phase.autonomous
    elif total >= 5 and rate >= 0.6:
        phase = Phase.coaching
    return PhaseMetrics(successes, total - successes, total, rate, streak, phase, category)


def check_history(learner, history):
    overall = expected_metrics(history)
    summary = learner.get_learning_summary()
    assert summary.metrics == overall
    assert summary.known_story_types == list(dict.fromkeys(row.category for row in history))
    by_type = {}
    for category in CATEGORIES:
        rows = [row for row in history if row.category == category]
        metrics = expected_metrics(rows, category)
        summary = learner.get_learning_summary(category)
        assert summary.story_type == category
        assert summary.metrics == metrics
        if rows:
            by_type[category] = metrics.to_dict()
        for split in ("train", "val", "test"):
            expected = [row.example() for row in rows if row.split == split]
            assert learner.get_training_batch(category, split) == expected, (category, split)
    assert learner.export_state() == ExportedState(
        version=1, phase_metrics={"global": overall.to_dict(), "by_story_type": by_type}
    )


def test_unwritten_category_sharing_file(tmp_path):
    learner = open_learner(tmp_path)
    tray = Tray("bed.1", "tray-0", 1)
    tray.write(learner)
    assert learner.get_training_batch("bed1", "train") == []
    assert learner.get_training_batch("bed.1", "train") == [tray.example()]


def test_batch_limit_applies_after_category_filter(tmp_path):
    learner = open_learner(tmp_path)
    # Both categories append to bed1.jsonl. All three stories are in train.
    Tray("bed.1", "tray-0", 0).write(learner)
    first_match = Tray("bed1", "tray-1", 1)
    first_match.write(learner)
    Tray("bed1", "tray-3", 0).write(learner)

    reopened = open_learner(tmp_path)
    assert reopened.get_training_batch("bed1", "train", batch_size=1) == [first_match.example()]


@pytest.mark.parametrize("first, second", [("bed-1", "bed1"), ("bed.1", "bed1"), ("a+b", "ab")])
def test_overlapping_ids_and_changed_grade(tmp_path, first, second):
    learner = open_learner(tmp_path)
    history = []
    for tray in (Tray(first, "tray-0", 1), Tray(second, "tray-0", 0), Tray(second, "tray-0", 1)):
        tray.write(learner)
        history.append(tray)
        check_history(learner, history)
        state = learner.export_state()
        learner = open_learner(tmp_path)
        learner.import_state(state)
        check_history(learner, history)


@pytest.mark.parametrize("seed", range(10))
def test_tray_category_orders(tmp_path, seed):
    rng = Random(seed)
    learner = open_learner(tmp_path)
    history = []
    actions = rng.choices(("write", "change", "read", "restore", "reopen"), weights=(6, 2, 2, 1, 2), k=50)
    for index, action in enumerate(actions):
        if action == "write" or not history:
            tray = Tray(rng.choice(CATEGORIES), f"tray-{index}", rng.randrange(2))
            tray.write(learner)
            history.append(tray)
        elif action == "change":
            selected = rng.choice(history)
            previous = next(
                row for row in reversed(history)
                if row.category == selected.category and row.story_id == selected.story_id
            )
            tray = Tray(previous.category, previous.story_id, 1 - previous.grade)
            tray.write(learner)
            history.append(tray)
        elif action == "read":
            # Reading one category first must not affect subsequent batches.
            row = rng.choice(history)
            assert row.example() in learner.get_training_batch(row.category, row.split)
        else:
            state = learner.export_state()
            if action == "reopen":
                learner = open_learner(tmp_path)
            learner.import_state(state)
        check_history(learner, history)
