"""Public weight and summary checks on synthetic, in-memory worksheets."""

import math
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, dataclass
from fractions import Fraction

import pytest

from apprentice.journey_evaluator import EvaluatorConfig, JourneyEvaluator, Step, Story, Weights


def test_direct_normalization():
    assert astuple(Weights(1., 1., 1., 1.)) == (0.25,) * 4


@pytest.mark.parametrize("scale", [1., 1e308, 10**400])
def test_equal_weights(scale):
    config = EvaluatorConfig(weights=(scale,) * 4)
    evaluator = JourneyEvaluator(config)
    story = Story([Step("vase", 0.4)])
    summary = evaluator.evaluate_detailed(story)
    assert astuple(summary) == (0.5, 1., 1., 1., 0.875)
    assert evaluator.evaluate(story) == 0.875
    assert astuple(config.weights) == (0.25,) * 4


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_config_rejects_nonfinite(bad):
    with pytest.raises(ValueError):
        EvaluatorConfig(weights=(bad, 1., 1., 1.))


@pytest.mark.parametrize("bad", [math.nan, math.inf, 0., -1.])
def test_direct_rejects_invalid(bad):
    with pytest.raises(ValueError):
        Weights(1., 1., 1., bad)


@pytest.mark.parametrize("seed", range(10))
def test_worksheet_reads(seed):
    rng = random.Random(seed)
    stories = (
        Story([]),
        Story([Step("vase", 0.4)]),
        Story([Step("clay", 0.2, {"shade": "red"}), Step("kiln", 0.9, {"shade": "blue"})]),
        Story([Step("rim", 0.3), Step("base", 0.6), Step("rim", 0.7)]),
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in range(50):
            raw = tuple(rng.randint(1, 1000) for _ in range(4))
            config = EvaluatorConfig(weights=raw)
            weights = astuple(config.weights)
            assert all(math.isfinite(w) and w > 0 for w in weights)
            assert math.fsum(weights) == pytest.approx(1., abs=1e-15)
            assert weights == pytest.approx(tuple(w / sum(raw) for w in raw), abs=1e-15)

            evaluator = JourneyEvaluator(config)
            read = evaluator.evaluate_detailed
            summaries = list(map(read, stories))
            for story, score in zip(stories, summaries):
                components = astuple(score)[:4]
                assert all(0 <= value <= 1 for value in (*components, score.composite))
                weighted = sum(w * Fraction(value) for w, value in zip(raw, components))
                assert score.composite == pytest.approx(float(weighted / sum(raw)), abs=1e-15)
                assert evaluator.evaluate(story) == score.composite

            assert list(map(read, reversed(stories))) == summaries[::-1]
            assert list(map(read, stories)) == summaries
            assert list(pool.map(read, stories * 2)) == summaries * 2


def test_subclass_metadata_does_not_affect_scoring():
    @dataclass(frozen=True)
    class LabeledWeights(Weights):
        revision: int = 4

    weights = LabeledWeights(1., 1., 1., 1.)
    evaluator = JourneyEvaluator(EvaluatorConfig(weights=weights))
    story = Story([Step("vase", 0.4)])
    assert evaluator.evaluate(story) == 0.875
    assert astuple(weights) == (0.25, 0.25, 0.25, 0.25, 4)


def test_mixed_scale_preserves_positive_weights():
    weights = EvaluatorConfig(weights=(math.ulp(0.0), 1e308, 1e308, 1e308)).weights
    assert 0 < weights.goal_completion < weights.step_efficiency
    assert math.fsum(astuple(weights)) == pytest.approx(1., abs=1e-15)


def test_config_validates_subclass_with_custom_initialization():
    class CustomWeights(Weights):
        def __post_init__(self):
            pass

    config = EvaluatorConfig(weights=CustomWeights(1., 1., 1., 1.))
    assert JourneyEvaluator(config).evaluate(Story([Step("vase", 0.4)])) == 0.875
    assert astuple(config.weights) == (0.25,) * 4
    with pytest.raises(ValueError):
        EvaluatorConfig(weights=CustomWeights(math.nan, 1., 1., 1.))
