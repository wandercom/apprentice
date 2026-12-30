"""Training batches must stay with the session that supplied each caption."""

from itertools import zip_longest
from random import Random
from types import SimpleNamespace

import pytest

from apprentice.phase_tracking import PhaseTracker
from apprentice.story_learner import ApprenticeStoryLearner
from apprentice.training_data_store import StoryCollector, StoryTrainingExample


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
    for label, expected in (("ink.dot", [original]), ("inkdot", [])):
        actual = fresh.get_training_batch(label, "train")
        if actual != expected:
            pytest.fail(f"{label}: {first_difference(expected, actual)}")


@pytest.mark.parametrize("second", ["inkdot", "charcoal"])
def test_corrected_caption(tmp_path, second):
    learner = new_learner(tmp_path)
    original = write_caption(learner, "ink.dot", 0, "sky fold")
    learner = restore(tmp_path, learner)
    correction = write_caption(learner, second, 1, "soft glow")
    mismatches = []
    for stage, view in (("current", learner), ("restored", restore(tmp_path, learner))):
        check_outcomes(view, None, [False, True])
        check_outcomes(view, "ink.dot", [False])
        check_outcomes(view, second, [True])
        for label, expected in (("ink.dot", [original]), (second, [correction])):
            actual = view.get_training_batch(label, "train")
            if actual != expected:
                mismatches.append(f"{stage} {label}: {first_difference(expected, actual)}")
    if mismatches:
        pytest.fail("\n".join(mismatches))


def first_difference(expected, actual):
    for position, (want, got) in enumerate(zip_longest(expected, actual)):
        if want is None:
            return f"batch[{position}] unexpected example {vars(got)}"
        if got is None:
            return f"batch[{position}] missing example {vars(want)}"
        if want != got:
            changes = ", ".join(
                f"{field}: expected {value!r}, got {getattr(got, field)!r}"
                for field, value in vars(want).items()
                if value != getattr(got, field)
            )
            return f"batch[{position}] story_id={want.story_id!r}, {changes}"


@pytest.mark.parametrize("second", ["inkdot", "charcoal"])
@pytest.mark.parametrize("seed", range(10))
def test_caption_orders(tmp_path, seed, second):
    rng = Random(seed)
    learner = new_learner(tmp_path)
    labels = ("ink.dot", second)
    outcomes = {None: [], "ink.dot": [], second: []}
    expected = {(label, split): [] for label in labels for split in ("train", "val", "test")}
    # For IDs 0–49, the first 16 SHA-256 hex digits modulo 100 give
    # validation buckets 80–89 and test buckets 90–99. All others train.
    held_out = {5: "val", 8: "test", 19: "test", 26: "test", 36: "val", 47: "test", 49: "val"}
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
            expected[label, held_out.get(index, "train")].append(example)
        elif action == "restore":
            learner = restore(tmp_path, learner)
        else:
            learner.get_learning_summary(label)

        for stage, view in (("current", learner), ("restored", restore(tmp_path, learner))):
            for session, results in outcomes.items():
                check_outcomes(view, session, results)
            for key, examples in expected.items():
                actual = view.get_training_batch(*key)
                location = (stage, *key)
                if actual != examples and location not in mismatches:
                    mismatches[location] = f"action {index} ({action}), {first_difference(examples, actual)}"
    if mismatches:
        pytest.fail("\n".join(f"{key}: {detail}" for key, detail in mismatches.items()))
