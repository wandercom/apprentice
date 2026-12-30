"""Offline checks for opt-in validation in the training pipeline."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from apprentice.cli.serve import ApprenticeServer
from apprentice.config_loader import EvaluatorConfig, FinetuningConfig
from apprentice.evaluators import ExactMatchEvaluator, StructuredMatchEvaluator
from apprentice.factory import RouterLocalAdapter
from apprentice.local_model_server import (
    InferenceRequest, InferenceSuccess, LocalBackendType, PromotionResult, PromotionStatus,
)
from apprentice.model_validator import PromotionDecision, ValidationConfig
from apprentice.task_validation import TaskValidator, ValidationAudit
from apprentice.training_data_store import TrainingDataStore, TrainingDataStoreConfig, TrainingExample


class StandIn:
    def __init__(self):
        self.calls = []
        self.promotions = []

    async def get_active_model(self):
        return self.promotions[-1] if self.promotions else ""

    async def infer(self, request):
        assert isinstance(request, InferenceRequest)
        self.calls.append(request)
        if request.model_id == "broken" and len(self.calls) == 3:
            raise RuntimeError("interrupted")
        if request.model_id == "offline":
            return SimpleNamespace(result_type="unavailable")
        text = "wrong" if request.model_id == "bad" else request.prompt
        return InferenceSuccess(
            text=text, model_id="other" if request.model_id == "mismatch" else request.model_id,
            tokens_generated=1, tokens_prompt=1, latency_ms=1.0,
            backend=next(iter(LocalBackendType)), request_id=request.request_id or "sample",
        )

    async def promote_model(self, new_model_id, smoke_test_prompt):
        self.promotions.append(new_model_id)
        return PromotionResult(status=PromotionStatus.success, is_active=True, new_model_id=new_model_id,
                               smoke_test_passed=True, duration_ms=1.0)


@pytest.fixture
def setup(tmp_path):
    store = TrainingDataStore()
    store.initialize(TrainingDataStoreConfig(base_dir=str(tmp_path), holdout_percentage=0.5))
    for i in range(50):
        text = '{"value": %d}' % i
        store.add_example(TrainingExample(task_type="sort", input=text, output=text, timestamp="2025-01-01T00:00:00Z"))
    task = SimpleNamespace(task_name="sort", evaluators=[
        EvaluatorConfig(type="exact_match", match_fields=[{"name": "value"}]),
    ])
    validator = TaskValidator(ValidationConfig(), {
        "exact_match": ExactMatchEvaluator(), "structured_match": StructuredMatchEvaluator(),
    }, store, StandIn(), Mock())
    return validator, task


def test_scores_and_prior_judgments(setup, tmp_path):
    validator, task = setup
    for index, candidate in enumerate(["bad", "good", "another"]):
        record = asyncio.run(validator.validate_task(candidate, task, tmp_path))
        expected = 0.0 if candidate == "bad" else 1.0
        assert record.validation_result.per_metric_scores == {"exact_match": expected}
        assert record.validation_result.aggregate_score == expected
        assert record.validation_result.prior_candidate_count == index
        assert record.final_decision == (
            PromotionDecision.REJECTED_BELOW_THRESHOLD if candidate == "bad" else PromotionDecision.PROMOTED
        )
    assert validator.model_server.promotions == ["good", "another"]
    store = validator.training_data_store
    store.add_example(store.iter_validation_examples("sort")[0])
    changed = asyncio.run(validator.validate_task("next", task, tmp_path))
    assert changed.validation_result.prior_candidate_count == 0


@pytest.mark.parametrize("candidate", ["broken", "offline", "mismatch"])
def test_incomplete_inference_rejects(setup, tmp_path, candidate):
    validator, task = setup
    record = asyncio.run(validator.validate_task(candidate, task, tmp_path))
    assert record.final_decision == PromotionDecision.REJECTED_EVALUATION_ERROR
    assert record.validation_result.per_metric_scores == {}
    assert not record.promotion_attempted
    assert not validator.model_server.promotions


def test_routing_follows_successful_promotion_only_when_enabled(setup, tmp_path):
    validator, task = setup
    client = validator.model_server
    router = RouterLocalAdapter(client, "base", task_models=validator.task_models)
    default_router = RouterLocalAdapter(client, "base")
    request = SimpleNamespace(prompt="sample", request_id="test", task_type="sort")
    assert asyncio.run(router.call(request)).model_id == "base"
    asyncio.run(validator.validate_task("good", task, tmp_path))
    assert asyncio.run(router.call(request)).model_id == "good"
    asyncio.run(validator.validate_task("mismatch", task, tmp_path))
    assert asyncio.run(router.call(request)).model_id == "good"
    assert asyncio.run(default_router.call(request)).model_id == "base"


def test_concurrent_tasks_and_retry_keep_independent_models(setup, tmp_path):
    validator, task = setup
    router = RouterLocalAdapter(validator.model_server, "base", task_models=validator.task_models)

    async def exercise():
        record = await validator.validate_task("sort-only", task, tmp_path)
        assert record.final_decision == PromotionDecision.PROMOTED
        sort = SimpleNamespace(prompt="sample", request_id="one", task_type="sort")
        translate = SimpleNamespace(prompt="sample", request_id="two", task_type="translate")
        results = await asyncio.gather(router.call(sort), router.call(translate))
        assert [result.model_id for result in results] == ["sort-only", "base"]
        assert (await router.call(translate)).model_id == "base"

    asyncio.run(exercise())


def test_not_enough_pairs(setup, tmp_path):
    validator, task = setup
    task.task_name = "empty"
    record = asyncio.run(validator.validate_task("good", task, tmp_path))
    assert record.final_decision == PromotionDecision.SKIPPED_NO_TEST_DATA
    assert "Not enough" in record.validation_result.evaluation_error_detail
    assert not validator.model_server.calls
    assert not validator.model_server.promotions


def test_pipeline_is_opt_in_and_keeps_pairs_out_of_training(setup, tmp_path, capsys):
    validator, task = setup
    task.evaluators.append(EvaluatorConfig(type="structured_match", match_fields=[{"name": "value"}]))
    store = validator.training_data_store
    training = FinetuningConfig(backend="custom", model_base="base", batch_size=10)
    assert training.enable_validation_and_promotion is False
    cfg = SimpleNamespace(tasks=[task], finetuning=training, training_data=SimpleNamespace(storage_dir=str(tmp_path)),
                          strict_structured_match=True)
    trainer = Mock()
    trainer.trigger_fine_tuning.return_value = SimpleNamespace(status="success", version_id="good")
    logger = Mock()
    validator.audit_logger = ValidationAudit(logger)
    server = ApprenticeServer(SimpleNamespace(
        _model_validator=validator, _training_data_store=store, _ft_orchestrator=trainer, _real_config=cfg,
    ))
    asyncio.run(server._run_pipeline())
    assert not validator.model_server.calls
    cfg.finetuning = FinetuningConfig(backend="custom", model_base="base", batch_size=10,
                                      enable_validation_and_promotion=True)
    asyncio.run(server._run_pipeline())
    assert "sort: Model promoted: good" in capsys.readouterr().out
    held = {pair.input for pair in store.iter_validation_examples("sort")}
    assert {req.prompt for req in validator.model_server.calls} == held
    assert all(req.model_id == "good" for req in validator.model_server.calls)
    assert trainer.trigger_fine_tuning.call_count == 2
    for call in trainer.trigger_fine_tuning.call_args_list:
        assert held.isdisjoint(example.user_prompt for example in call.args[0])
    validated, promoted = [call.args[0] for call in logger.log.call_args_list]
    assert promoted.details["candidate_model_id"] == "good"
    assert validated.details["prior_candidate_count"] == 0
    assert validated.details["per_metric_scores"] == {"exact_match": 1.0, "structured_match": 1.0}


def test_semantic_validation_uses_configured_models(setup, tmp_path, monkeypatch):
    validator, task = setup
    # Reproduce the shared factory registry entry for semantic tasks.
    validator.evaluators["semantic_similarity"] = StructuredMatchEvaluator()
    models = ["embedding-a", "embedding-b"]
    task.evaluators = [
        EvaluatorConfig(type="semantic_similarity", semantic_model=model, match_fields=[{"name": "value"}])
        for model in models
    ]
    loaded = {}

    def get_embeddings(evaluator, model_name):
        loaded.setdefault(evaluator, model_name)
        assert loaded[evaluator] == model_name
        return lambda texts: [[0.0, 1.0] if text == "wrong" else [1.0, 0.0] for text in texts]

    monkeypatch.setattr("apprentice.evaluators.SemanticSimilarityEvaluator._get_embed_fn", get_embeddings)
    for candidate, expected, decision in [
        ("good", 1.0, PromotionDecision.PROMOTED),
        ("bad", 0.0, PromotionDecision.REJECTED_BELOW_THRESHOLD),
    ]:
        record = asyncio.run(validator.validate_task(candidate, task, tmp_path))
        assert record.final_decision == decision
        assert record.validation_result.per_metric_scores == {
            "semantic_similarity": expected, "semantic_similarity_2": expected,
        }
        assert record.validation_result.aggregate_score == expected
    assert set(loaded.values()) == set(models)
    assert validator.model_server.promotions == ["good"]
