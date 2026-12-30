"""Training batches must stay with the session that supplied each caption."""

from random import Random
from types import SimpleNamespace

import pytest

from apprentice.phase_tracking import PhaseTracker
from apprentice.story_learner import ApprenticeStoryLearner
from apprentice.training_data_store import SplitName, StoryCollector, StoryTrainingExample, compute_split


class StaticEvaluator:
    def evaluate_detailed(self, story):
        caption = story.steps[-1].context["caption"]
        return SimpleNamespace(goal_completion=float(caption == "soft glow"))


def new_learner(directory):
    return ApprenticeStoryLearner(StaticEvaluator(), PhaseTracker(), StoryCollector(str(directory)))


def restore(directory, learner):
    state = learner.export_state()
    fresh = new_learner(directory)
    fresh.import_state(state)
    return fresh


def write_caption(learner, label, index, caption):
    story = SimpleNamespace(
        story_id=str(index),
        story_type=label,
        steps=[
            SimpleNamespace(task_type="draw", input_data={}, output_data={"drawing": "orb"}),
            SimpleNamespace(task_type="caption", input_data={"index": index}, output_data={"caption": caption}),
        ],
    )
    result = learner.process_story(story)
    assert result.stored and result.phase_metric_recorded
    return StoryTrainingExample(str(index), 1, {"drawing": "orb"}, {"index": index}, {"caption": caption})


def check_outcomes(learner, label, outcomes):
    metrics = learner.get_learning_summary(label).metrics
    assert metrics.total_attempts == len(outcomes)
    assert metrics.success_count == sum(outcomes)
    assert metrics.failure_count == outcomes.count(False)


def test_untouched_session_after_restore(tmp_path):
    learner = new_learner(tmp_path)
    original = write_caption(learner, "ink.dot", 0, "sky fold")
    fresh = restore(tmp_path, learner)
    check_outcomes(fresh, "inkdot", [])
    assert fresh.get_training_batch("ink.dot", "train") == [original]
    assert fresh.get_training_batch("inkdot", "train") == []


@pytest.mark.parametrize("second", ["inkdot", "charcoal"])
def test_corrected_caption(tmp_path, second):
    learner = new_learner(tmp_path)
    original = write_caption(learner, "ink.dot", 0, "sky fold")
    learner = restore(tmp_path, learner)
    correction = write_caption(learner, second, 1, "soft glow")
    for view in (learner, restore(tmp_path, learner)):
        check_outcomes(view, None, [False, True])
        check_outcomes(view, "ink.dot", [False])
        check_outcomes(view, second, [True])
        batches = {label: view.get_training_batch(label, "train") for label in ("ink.dot", second)}
        assert batches == {"ink.dot": [original], second: [correction]}


@pytest.mark.parametrize("second", ["inkdot", "charcoal"])
@pytest.mark.parametrize("seed", range(10))
def test_caption_orders(tmp_path, seed, second):
    rng = Random(seed)
    learner = new_learner(tmp_path)
    labels = ("ink.dot", second)
    outcomes = {None: [], "ink.dot": [], second: []}
    expected = {(label, split.value): [] for label in labels for split in SplitName}
    # Keep exercising the full order even when the first write exposes a leak.
    mismatches = {}
    actions = rng.choices(("write", "correct", "read", "restore"), weights=(4, 3, 2, 1), k=50)
    for index, action in enumerate(actions):
        label = rng.choice(labels)
        if action in ("write", "correct"):
            success = action == "correct"
            example = write_caption(learner, label, index, "soft glow" if success else "sky fold")
            outcomes[label].append(success)
            outcomes[None].append(success)
            expected[label, compute_split(example.story_id).value].append(example)
        elif action == "restore":
            learner = restore(tmp_path, learner)
        else:
            learner.get_learning_summary(label)

        for stage, view in (("current", learner), ("restored", restore(tmp_path, learner))):
            for session, results in outcomes.items():
                check_outcomes(view, session, results)
            for key, examples in expected.items():
                actual = view.get_training_batch(*key)
                if actual != examples:
                    mismatches.setdefault((stage, *key), (index, list(examples), actual))
    assert not mismatches
