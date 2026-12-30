"""Summary reads and restores interleaved with local story writes."""

from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from apprentice.phase_tracking import Phase, PhaseMetrics, PhaseTracker
from apprentice.story_learner import ApprenticeStoryLearner, ExportedState, LearningStateError
from apprentice.training_data_store import SplitName, StoryCollector, StoryTrainingExample, compute_split


class LocalEvaluator:
    def evaluate_detailed(self, story):
        return SimpleNamespace(goal_completion=float(bool(story.steps[-1].context["answer"])))


def new_view(directory):
    return ApprenticeStoryLearner(LocalEvaluator(), PhaseTracker(), StoryCollector(directory))


def process(learner, color, index, answer):
    story_id = f"story-{index}"
    story = SimpleNamespace(
        story_id=story_id,
        story_type=color,
        steps=[
            SimpleNamespace(task_type="pick", input_data={}, output_data={"color": color}),
            SimpleNamespace(task_type="reply", input_data={"index": index}, output_data={"answer": answer}),
        ],
    )
    result = learner.process_story(story)
    assert result.stored and result.phase_metric_recorded
    return StoryTrainingExample(story_id, 1, {"color": color}, {"index": index}, {"answer": answer})


def expected_metrics(outcomes, color=None):
    total = len(outcomes)
    successes = sum(outcomes)
    rate = successes / total if total else 0.0
    streak = 0
    for success in reversed(outcomes):
        if not success:
            break
        streak += 1
    phase = Phase.observation
    if total >= 10 and rate >= 0.8 and streak >= 5:
        phase = Phase.autonomous
    elif total >= 5 and rate >= 0.6:
        phase = Phase.coaching
    return PhaseMetrics(successes, total - successes, total, rate, streak, phase, color)


class TestSummaryOrders(TestCase):
    def reject_import(self, learner):
        before = learner.export_state()
        with self.assertRaises(LearningStateError):
            learner.import_state({
                "version": 1,
                "phase_metrics": {"global": PhaseMetrics().to_dict(), "by_story_type": {"green": {}}},
            })
        self.assertEqual(learner.export_state(), before)

    def test_unseen_summary(self):
        with TemporaryDirectory() as directory:
            learner = new_view(directory)
            before = learner.export_state()
            summary = learner.get_learning_summary("green")
            self.assertEqual(summary.metrics, PhaseMetrics(story_type="green"))
            self.assertEqual(learner.get_learning_summary().known_story_types, [])
            self.assertEqual(learner.export_state(), before)

    def test_rejected_restore_after_red(self):
        with TemporaryDirectory() as directory:
            learner = new_view(directory)
            example = process(learner, "red", 0, "yes")
            self.reject_import(learner)
            self.check_view(learner, [True], {"red": [True]}, {("red", compute_split(example.story_id)): [example]})

    def check_view(self, learner, outcomes, by_color, examples):
        before = learner.export_state()
        global_metrics = expected_metrics(outcomes)
        summary = learner.get_learning_summary()
        self.assertEqual(summary.known_story_types, list(by_color))
        self.assertEqual(summary.metrics, global_metrics)
        self.assertEqual(summary.phase, global_metrics.current_phase)
        expected = {"global": global_metrics.to_dict(), "by_story_type": {}}
        for color in ("red", "green", "blue"):
            metrics = expected_metrics(by_color.get(color, []), color)
            if color in by_color:
                expected["by_story_type"][color] = metrics.to_dict()
            summary = learner.get_learning_summary(color)
            self.assertEqual(summary.story_type, color)
            self.assertEqual(summary.metrics, metrics)
            self.assertEqual(summary.phase, metrics.current_phase)
            for split in SplitName:
                batch = learner.get_training_batch(color, split.value)
                self.assertEqual(batch, examples.get((color, split), []))
        self.assertEqual(before, ExportedState(version=1, phase_metrics=expected))
        self.assertEqual(learner.export_state(), before)
        self.assertEqual(learner.get_learning_summary().known_story_types, list(by_color))

    def test_seeded_orders(self):
        for seed in range(10):
            with self.subTest(seed=seed), TemporaryDirectory() as directory:
                self.run_order(seed, directory)

    def run_order(self, seed, directory):
        rng = Random(seed)
        learner = new_view(directory)
        outcomes, by_color, examples = [], {}, {}
        actions = rng.choices(("write", "read", "reject", "repeat", "fresh"), weights=(5, 2, 2, 2, 1), k=50)
        for index, action in enumerate(actions):
            color = rng.choice(("red", "green", "blue"))
            if action == "write":
                answer = rng.choice(("", "yes", "first\nsecond"))
                example = process(learner, color, index, answer)
                outcomes.append(bool(answer))
                by_color.setdefault(color, []).append(bool(answer))
                examples.setdefault((color, compute_split(example.story_id)), []).append(example)
            elif action == "read":
                learner.get_learning_summary(color)
            elif action == "reject":
                self.reject_import(learner)
            elif action == "repeat":
                state = learner.export_state()
                learner.import_state(state)
                self.check_view(learner, outcomes, by_color, examples)
                learner.import_state(state)
            else:
                state = learner.export_state()
                learner = new_view(directory)
                learner.import_state(state)
            self.check_view(learner, outcomes, by_color, examples)
