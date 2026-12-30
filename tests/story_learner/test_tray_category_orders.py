"""Check story batches against the original writes, including across disk reads."""

from hashlib import sha256
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from apprentice.phase_tracking import PhaseTracker
from apprentice.story_learner import ApprenticeStoryLearner
from apprentice.training_data_store import StoryCollector


class LocalEvaluator:
    def evaluate_detailed(self, story):
        return SimpleNamespace(goal_completion=float(story.steps[-1].context["mapped"]))


def open_learner(directory):
    return ApprenticeStoryLearner(LocalEvaluator(), PhaseTracker(), StoryCollector(directory))


def expected_split(story_id):
    # The first 64 bits assign 80/10/10 buckets independently of the reader.
    bucket = int(sha256(story_id.encode()).hexdigest()[:16], 16) % 100
    return "train" if bucket < 80 else "val" if bucket < 90 else "test"


class TestTrayCategoryOrders(TestCase):
    def write(self, learner, records, category, mapped):
        story_id = f"tray-{len(records)}"
        story = SimpleNamespace(
            story_id=story_id,
            story_type=category,
            steps=[
                SimpleNamespace(task_type="pick", input_data={}, output_data={"source": category}),
                SimpleNamespace(task_type="map", input_data={"tray": story_id}, output_data={"mapped": mapped}),
            ],
        )
        result = learner.process_story(story)
        self.assertTrue(result.stored and result.phase_metric_recorded)
        self.assertEqual((result.story_id, result.story_type), (story_id, category))
        self.assertEqual(result.journey_score.goal_completion, float(mapped))
        records.append((story_id, category, mapped))

    def check_metrics(self, learner, records, categories):
        exported = learner.export_state().phase_metrics
        written = {source for _, source, _ in records}
        self.assertEqual(set(exported["by_story_type"]), written)
        self.assertCountEqual(learner.get_learning_summary().known_story_types, written)
        for category in (None, *categories):
            grades = [grade for _, source, grade in records if category is None or source == category]
            successes = sum(grades)
            expected = {
                "story_type": category,
                "success_count": successes,
                "failure_count": len(grades) - successes,
                "total_attempts": len(grades),
                "success_rate": successes / len(grades) if grades else 0.0,
            }
            summary = learner.get_learning_summary(category)
            for key, value in expected.items():
                self.assertEqual(getattr(summary.metrics, key), value, (category, key))
            if category is None or category in written:
                metrics = exported["global"] if category is None else exported["by_story_type"][category]
                self.assertEqual({key: metrics[key] for key in expected}, expected)

    def check_batch(self, learner, records, category, split, action, errors):
        expected = [
            (story_id, 1, {"source": source}, {"tray": story_id}, {"mapped": grade})
            for story_id, source, grade in records
            if source == category and expected_split(story_id) == split
        ]
        actual = [
            (row.story_id, row.step_index, row.context, row.input_data, row.expected_output)
            for row in learner.get_training_batch(category, split)
        ]
        # Finish every action even when an earlier batch leaked a story.
        if actual != expected:
            errors.append((action, category, split, expected, actual))

    def check_view(self, learner, records, categories, action, errors):
        self.check_metrics(learner, records, categories)
        for category in categories:
            for split in ("train", "val", "test"):
                self.check_batch(learner, records, category, split, action, errors)

    def replay(self, categories, actions):
        records, errors = [], []
        with TemporaryDirectory() as directory:
            learner = open_learner(directory)
            for index, (action, category, mapped) in enumerate(actions):
                if action == "write":
                    self.write(learner, records, category, mapped)
                elif action == "read":
                    self.check_batch(learner, records, category, "train", (index, action), errors)
                else:
                    state = learner.export_state()
                    if action == "reopen":
                        learner = open_learner(directory)
                    learner.import_state(state)
                self.check_view(learner, records, categories, (index, action), errors)
        if errors:
            action, category, split, expected, actual = errors[-1]
            self.assertEqual(actual, expected, f"{action} {category=} {split=} ({len(errors)} batch mismatches)")

    def test_unwritten_category(self):
        self.replay(("bed1", "bed.1"), [("write", "bed.1", True)])

    def replay_changed_outcome(self, source):
        self.replay((source, "bed1"), [
            ("write", source, True),
            ("write", "bed1", False),
            ("reopen", None, None),
        ])

    def test_distinct_categories_after_reopen(self):
        self.replay_changed_outcome("bed-1")

    def test_overlapping_categories_after_reopen(self):
        self.replay_changed_outcome("bed.1")

    def replay_seed(self, seed):
        categories = ("bed.1", "bed1", "bed-1")
        rng = Random(seed)
        actions = rng.choices(("write", "read", "restore", "reopen"), weights=(5, 2, 1, 2), k=50)
        self.replay(categories, [
            (action, rng.choice(categories), rng.choice((True, False))) for action in actions
        ])

    def test_seeded_orders_0(self):
        self.replay_seed(0)

    def test_seeded_orders_1(self):
        self.replay_seed(1)

    def test_seeded_orders_2(self):
        self.replay_seed(2)

    def test_seeded_orders_3(self):
        self.replay_seed(3)

    def test_seeded_orders_4(self):
        self.replay_seed(4)

    def test_seeded_orders_5(self):
        self.replay_seed(5)

    def test_seeded_orders_6(self):
        self.replay_seed(6)

    def test_seeded_orders_7(self):
        self.replay_seed(7)

    def test_seeded_orders_8(self):
        self.replay_seed(8)

    def test_seeded_orders_9(self):
        self.replay_seed(9)
