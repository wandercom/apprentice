"""Task-scoped validation against a snapshot of the store's held-out pairs."""

import asyncio
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .audit_log import AuditEntry, EventType
from .evaluators import EvaluatorType, SemanticSimilarityEvaluator, TaskEvaluatorConfig, TaskResponse
from .local_model_server import InferenceRequest, InferenceResult, PromotionResult, PromotionStatus
from .model_validator import (
    ModelValidator, PromotionDecision, PromotionRecord, TestSetReference, ValidationResult,
)


class CandidateClient(Protocol):
    async def infer(self, request: InferenceRequest) -> InferenceResult: ...

    async def promote_model(self, new_model_id: str, smoke_test_prompt: str) -> PromotionResult: ...


def snapshot(store, task):
    pairs = list(store.iter_validation_examples(task))
    contents = sorted((pair.input, pair.output) for pair in pairs)
    digest = hashlib.sha256(json.dumps(contents).encode()).hexdigest()
    return pairs, TestSetReference(test_set_id=task, content_hash=digest, sample_count=len(pairs))


def prior_count(directory, reference, judged):
    """Atomically count completed judgments across restarts without storing examples."""
    key = (reference.test_set_id, reference.content_hash)
    with closing(sqlite3.connect(Path(directory) / "validation.sqlite3")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS attempts (task TEXT, digest TEXT, n INTEGER, PRIMARY KEY(task, digest))")
        if judged:
            db.execute("INSERT INTO attempts VALUES (?, ?, 1) ON CONFLICT(task, digest) DO UPDATE SET n=n+1", key)
        row = db.execute("SELECT n FROM attempts WHERE task=? AND digest=?", key).fetchone()
        return row[0] - int(judged) if row else 0


def task_metrics(registry, task, strict):
    metrics = {}
    for spec in task.evaluators:
        name = spec.type.value
        options = {}
        if name == "semantic_similarity":
            options["model_name"] = spec.semantic_model
            # Each instance caches its first embedding model. Keep distinct specs isolated.
            evaluator = SemanticSimilarityEvaluator()
        elif name in ("exact_match", "structured_match"):
            evaluator = registry[name]
        else:
            raise ValueError(f"Unsupported validation evaluator: {name}")
        config = TaskEvaluatorConfig(
            evaluator_type=EvaluatorType(name),
            match_fields=[field.name for field in spec.match_fields],
            strict_structured_match=strict,
            **options,
        )
        label = name if name not in metrics else f"{name}_{len(metrics) + 1}"
        metrics[label] = evaluator, config
    return metrics


def response(task, output, timestamp, config):
    fields = {}
    if config.evaluator_type == EvaluatorType.structured_match:
        fields = json.loads(output)
        if not isinstance(fields, dict) or not any(name in fields for name in config.match_fields):
            raise ValueError("Expected structured output with configured fields")
    return TaskResponse(task_id=task, output=output, fields=fields, timestamp=timestamp)


class ValidationAudit:
    def __init__(self, logger):
        self.logger = logger

    def log_validation_result(self, result):
        self.logger.log(AuditEntry(
            task_name=result.test_set_reference.test_set_id,
            event_type=EventType.model_validated,
            details=result.model_dump(mode="json", exclude={"evaluation_error_detail"}),
        ))

    def log_promotion_record(self, record):
        if record.final_decision == PromotionDecision.PROMOTED:
            self.logger.log(AuditEntry(
                task_name=record.validation_result.test_set_reference.test_set_id,
                event_type=EventType.model_promoted,
                details={"candidate_model_id": record.validation_result.candidate_model_id,
                         "previous_model_id": record.previous_model_id},
            ))


class TaskValidator(ModelValidator):
    model_server: CandidateClient

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.task_models: dict[str, str] = {}

    async def validate_task(self, candidate_id, task, directory, strict=False):
        name = task.task_name
        timestamp = datetime.now(timezone.utc).isoformat()
        reference = TestSetReference(test_set_id=name, content_hash="", sample_count=0)
        completed = prior = 0
        scores = {}
        aggregate = 0.0
        failed = []
        detail = ""
        try:
            pairs, reference = await asyncio.to_thread(snapshot, self.training_data_store, name)
            if len(pairs) < self.config.min_test_samples:
                decision = PromotionDecision.SKIPPED_NO_TEST_DATA
                detail = f"Not enough validation pairs: {len(pairs)}, need {self.config.min_test_samples}"
            else:
                metrics = task_metrics(self.evaluators, task, strict)
                totals = dict.fromkeys(metrics, 0.0)
                for pair in pairs:
                    result = await self.model_server.infer(InferenceRequest(prompt=pair.input, model_id=candidate_id))
                    if result.result_type != "success":
                        raise RuntimeError("Candidate inference unavailable")
                    if result.model_id != candidate_id:
                        raise RuntimeError("Inference response did not match the candidate model ID")
                    for label, (evaluator, config) in metrics.items():
                        score = evaluator.evaluate(
                            response(name, result.text, pair.timestamp, config),
                            response(name, pair.output, pair.timestamp, config),
                            config,
                        )
                        if score.error:
                            raise ValueError(score.error)
                        totals[label] += score.score
                    completed += 1
                scores = {label: total / completed for label, total in totals.items()}
                aggregate, decision, failed = self._judge_scores(scores)
        except Exception as exc:
            decision = PromotionDecision.REJECTED_EVALUATION_ERROR
            detail = str(exc)

        judged = decision in (PromotionDecision.PROMOTED, PromotionDecision.REJECTED_BELOW_THRESHOLD)
        try:
            prior = await asyncio.to_thread(prior_count, directory, reference, judged)
        except sqlite3.Error as exc:
            decision = PromotionDecision.REJECTED_EVALUATION_ERROR
            detail = f"Cannot record validation history: {exc}"

        validation = self._log_and_return_validation(ValidationResult(
            candidate_model_id=candidate_id, timestamp_utc=timestamp, test_set_reference=reference,
            threshold_used=self.config.promotion_threshold, threshold_comparison_used=self.config.threshold_comparison,
            decision=decision, evaluation_error_detail=detail, samples_evaluated=completed,
            prior_candidate_count=prior, per_metric_scores=scores, aggregate_score=aggregate,
            failed_per_metric_thresholds=failed,
        ))
        if decision != PromotionDecision.PROMOTED:
            return self.promote_candidate(validation)

        started = datetime.now(timezone.utc)
        previous = error = ""
        final = PromotionDecision.SWAP_FAILED
        try:
            swap = await asyncio.wait_for(
                self.model_server.promote_model(candidate_id, "Reply with OK"),
                timeout=self.config.swap_timeout_seconds,
            )
            previous = self.task_models.get(name, "")
            if (swap.status in (PromotionStatus.success, PromotionStatus.already_active)
                    and swap.is_active and swap.new_model_id == candidate_id):
                self.task_models[name] = candidate_id
                final = PromotionDecision.PROMOTED
            else:
                error = swap.detail or swap.status.value
        except Exception as exc:
            error = str(exc)
        ended = datetime.now(timezone.utc)
        return self._log_and_return_promotion(PromotionRecord(
            validation_result=validation, promotion_attempted=True, final_decision=final,
            swap_started_utc=started.isoformat(), swap_completed_utc=ended.isoformat(),
            swap_duration_seconds=(ended - started).total_seconds(), previous_model_id=previous,
            swap_error_detail=error,
        ))
