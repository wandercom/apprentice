"""Shared, frozen Pydantic contracts and their factories (PACT:data_models)."""
import json
import uuid
from bisect import bisect_right
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from math import isfinite
from typing import Annotated, Any, ClassVar, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationInfo, ValidatorFunctionWrapHandler
from pydantic import ValidationError as PydanticValidationError, create_model, field_validator, model_serializer

def _enum(name, doc, members):
    return Enum(name, {"__doc__": doc, **{key: key for key in members.split()}}, type=str, module=__name__)

def _model(name, doc, *checks, extra=None, **fields):  # Required types or (type, default) pairs.
    config = ConfigDict(frozen=True, strict=True, **({"extra": extra} if extra else {}))
    definitions = {key: value if isinstance(value, tuple) else (value, ...) for key, value in fields.items()}
    return create_model(name, __module__=__name__, __doc__=doc, __config__=config,
                        __validators__={check.__name__: check for check in checks}, **definitions)

def _date(field="created_at", *others, optional=False, utc=False):
    kind = Optional[datetime] if optional else datetime
    def validate(cls, v: kind) -> kind:
        if (v is not None or not optional) and v.tzinfo is None:
            raise ValueError(f"{'period datetime' if others else field} must be timezone-aware")
        if utc and v is not None and v.utcoffset().total_seconds() != 0:
            raise ValueError(f"{field} must be {'None or ' if optional else ''}a UTC-aware datetime")
        return v
    validate.__name__ = "validate_" + (f"{field}_utc" if utc else field if optional else "aware_datetime")
    return field_validator(field, *others)(validate)

def _check(name, predicate, message, source, result, *fields):
    def validate(cls, v: source) -> result:
        if not predicate(v):
            raise ValueError(message)
        return v
    validate.__name__ = "validate_" + name
    return field_validator(*fields)(validate)

def _nonempty(field):
    return _check(field, bool, f"{field} cannot be empty", str, str, field)

def _dicts(*fields, named=False):
    method = f"{fields[0]}_dict" if named else "dict"
    message = f"{fields[0]} must be a dict" if named else "Must be a dict"
    return _check(method, lambda v: isinstance(v, dict), message, Any, dict, *fields)

Phase = _enum("Phase", "StrEnum representing the current operational phase.",
              "PHASE_1_REMOTE_ONLY PHASE_2_SAMPLING PHASE_3_LOCAL_PRIMARY")
RoutingDecision = _enum("RoutingDecision", "StrEnum representing where a request is routed.",
                        "REMOTE LOCAL LOCAL_WITH_REMOTE_COMPARISON LOCAL_FALLBACK_TO_REMOTE")
EvaluatorType = _enum("EvaluatorType", "StrEnum representing the type of evaluator used for comparing responses.",
                      "EXACT_MATCH FUZZY_MATCH SEMANTIC_SIMILARITY LLM_JUDGE CUSTOM")
BudgetPeriodUnit = _enum("BudgetPeriodUnit", "StrEnum for budget period granularity.", "HOURLY DAILY WEEKLY MONTHLY")
EvaluationResultType = _enum("EvaluationResultType", "StrEnum discriminator for the EvaluationResult discriminated "
    "union.", "EXACT_MATCH_RESULT FUZZY_MATCH_RESULT SEMANTIC_SIMILARITY_RESULT LLM_JUDGE_RESULT CUSTOM_RESULT")
TaskId = Annotated[str, Field(min_length=1, max_length=128, pattern=r'^[a-z][a-z0-9_-]*$')]
ModelId = Annotated[str, Field(min_length=1, max_length=256)]
ConfidenceScore = Annotated[float, Field(ge=0.0, le=1.0)]
CostAmount = Annotated[Decimal, Field(ge=0)]
AwareDatetime = datetime
_Count = Annotated[int, Field(ge=0)]
_Text = Annotated[str, Field(min_length=1)]
_EmptyDict = (dict, Field(default_factory=dict))
_EmptyList = (list, Field(default_factory=list))

class TaskRequest(BaseModel, frozen=True, strict=True, extra="forbid"):
    """Frozen Pydantic model representing an incoming task request."""
    request_id: str
    task_id: TaskId
    input_data: dict
    created_at: AwareDatetime
    metadata: dict = Field(default_factory=dict)
    validate_dict = _dicts("input_data", "metadata")

    @field_validator('created_at')
    @classmethod
    def validate_aware_datetime(cls, v: datetime) -> datetime:
        if v.tzinfo is None or v.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return v

TaskResponse = _model("TaskResponse", "Frozen Pydantic model representing the response to a task request.",
    _date(), _dicts("output_data", "metadata"), extra="forbid", request_id=str, task_id=TaskId, output_data=dict,
    model_used=ModelId, routing_decision=RoutingDecision, phase=Phase, confidence_at_decision=ConfidenceScore,
    created_at=datetime, latency_ms=Annotated[float, Field(ge=0.0)], cost_incurred=CostAmount, metadata=_EmptyDict)
BudgetPeriod = _model("BudgetPeriod", "Frozen Pydantic model tracking a single budget period window.",
    _date("period_start", "period_end"), unit=BudgetPeriodUnit, period_start=datetime, period_end=datetime)
BudgetState = _model("BudgetState", "Frozen Pydantic model representing current budget state (extra='ignore' for "
    "persistence).", _date("last_updated"), extra="ignore", task_id=TaskId, total_budget=CostAmount, spent=CostAmount,
    remaining=Decimal, period=BudgetPeriod, is_exhausted=bool, last_updated=datetime, request_count=_Count)

class ConfidenceSnapshot(BaseModel):
    """Frozen Pydantic model capturing the confidence state for a task at a point in time."""
    model_config = ConfigDict(frozen=True, strict=True)
    _timestamp_adapter: ClassVar[TypeAdapter[datetime]] = TypeAdapter(datetime)
    task_id: TaskId
    score: ConfidenceScore
    phase: Phase
    sample_count: _Count
    last_updated: AwareDatetime
    threshold_phase2: ConfidenceScore
    threshold_phase3: ConfidenceScore
    trend: float = 0.0
    validate_score_not_nan = _check("score_not_nan", isfinite, "score cannot be NaN or infinite", float, float, "score")

    @field_validator("last_updated", mode="wrap")
    def _parse_last_updated(cls, value: Any, parse: ValidatorFunctionWrapHandler, info: ValidationInfo) -> datetime:
        try:
            if isinstance(value, str) and info.mode != "python":
                value = cls._timestamp_adapter.validate_json(json.dumps(value), strict=True)
            return parse(value)
        except PydanticValidationError as exc:  # Never retry a strict Python type error.
            if isinstance(value, str) and exc.errors()[0]["type"] in {"datetime_parsing", "datetime_from_date_parsing"}:
                with suppress(ValueError):
                    parsed = datetime.fromisoformat(value)
                    if cls.serialize_last_updated(parsed) == value:  # Only the exact overflow fallback.
                        return parsed
            raise

    @field_validator("last_updated")
    def validate_aware_datetime(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("last_updated must be timezone-aware")
        return v

    @model_serializer(mode="wrap")  # serialize_as_any bypasses field serializers.
    def _serialize_snapshot(self, handler, info):
        data = handler(self)
        if info.mode == "json" and "last_updated" in data:
            data["last_updated"] = self.serialize_last_updated(self.last_updated)
        return data

    @staticmethod  # Pydantic drops offset seconds. Try UTC, then ±23:59.
    def serialize_last_updated(value: datetime) -> datetime | str:
        if (offset := value.utcoffset()) is None or not offset % timedelta(minutes=1):
            return value
        for zone in (timezone.utc, timezone.max if offset > timedelta(0) else timezone.min):
            with suppress(OverflowError):
                return (value + (zone.utcoffset(None) - offset)).replace(tzinfo=zone)
        return value.isoformat()  # No whole-minute offset can keep this instant in years 1–9999.

AuditEntry = _model("AuditEntry", "Frozen Pydantic model representing a single auditable decision.", _date("timestamp"),
    _nonempty("request_id"), _dicts("metadata"), extra="forbid", timestamp=datetime, request_id=str, task_id=TaskId,
    routing_decision=RoutingDecision, model_used=ModelId, confidence_at_decision=ConfidenceScore, phase=Phase,
    cost=CostAmount, latency_ms=Annotated[float, Field(ge=0.0)], sampling_probability=(Optional[float], None),
    fallback_triggered=bool, error=(Optional[str], None), metadata=_EmptyDict)
SamplingDecision = _model("SamplingDecision",
    "Frozen Pydantic model representing a routing/sampling decision made by the Router.",
    _date("decided_at"), _nonempty("rationale"), request_id=str, task_id=TaskId, decision=RoutingDecision,
    sampling_probability=ConfidenceScore, phase=Phase, confidence_at_decision=ConfidenceScore,
    budget_remaining=CostAmount, rationale=str, decided_at=datetime)
TrainingExample = _model("TrainingExample", "Frozen Pydantic model representing a single training example.",
    _date(), _nonempty("source_request_id"), _dicts("input_data", "output_data"),
    example_id=str, task_id=TaskId, input_data=dict, output_data=dict, model_id=ModelId, created_at=datetime,
    quality_score=(Optional[ConfidenceScore], None), source_request_id=str)
ExactMatchResult = _model("ExactMatchResult", "Evaluation result for exact match comparison.",
    result_type=EvaluationResultType, is_match=bool, matched_fields=_EmptyList, mismatched_fields=_EmptyList)
FuzzyMatchResult = _model("FuzzyMatchResult", "Evaluation result for fuzzy/approximate match comparison.",
    result_type=EvaluationResultType, similarity_score=ConfidenceScore, threshold=ConfidenceScore, is_pass=bool)
SemanticSimilarityResult = _model("SemanticSimilarityResult", "Evaluation result for semantic similarity comparison.",
    result_type=EvaluationResultType, similarity_score=ConfidenceScore, threshold=ConfidenceScore,
    is_pass=bool, embedding_model=str)
LlmJudgeResult = _model("LlmJudgeResult", "Evaluation result from an LLM-as-judge comparison.",
    result_type=EvaluationResultType, score=ConfidenceScore, threshold=ConfidenceScore, is_pass=bool,
    judge_model_id=ModelId, reasoning=str, cost=CostAmount)
CustomEvalResult = _model("CustomEvalResult", "Evaluation result from a custom/plugin evaluator.", _dicts("details"),
    result_type=EvaluationResultType, score=ConfidenceScore, is_pass=bool, evaluator_name=str, details=_EmptyDict)
EvaluationResult = Union[ExactMatchResult, FuzzyMatchResult, SemanticSimilarityResult, LlmJudgeResult, CustomEvalResult]
ComparisonPair = _model("ComparisonPair", "Frozen Pydantic model representing a side-by-side comparison of remote vs. "
    "local model outputs.", _date(), _dicts("input_data", "remote_output", "local_output"), pair_id=str, task_id=TaskId,
    input_data=dict, remote_output=dict, local_output=dict, remote_model_id=ModelId, local_model_id=ModelId,
    evaluation_result=(Optional[EvaluationResult], None), created_at=datetime, source_request_id=str)
ModelVersion = _model("ModelVersion", "Frozen Pydantic model representing a versioned local model "
    "(extra='ignore' for persistence).", _date(), _date("promoted_at", optional=True), _nonempty("path"),
    extra="ignore", version_id=str, model_id=ModelId, path=str, validation_score=ConfidenceScore,
    promoted_at=(Optional[datetime], None), created_at=datetime, training_example_count=_Count,
    parent_version_id=(Optional[str], None), is_active=bool)
StoryStep = _model("StoryStep", "A single chronological step in a learning story. Immutable (frozen=True).\n"
    "Represents one task execution with its inputs, outputs, model used, and\noptional confidence score.",
    _dicts("metadata", named=True), step_id=_Text, task_type=_Text, input_data=Any, output_data=(Any, None),
    model_used=_Text, confidence_at_step=(Optional[ConfidenceScore], None), metadata=_EmptyDict)
Story = _model("Story", "An ordered collection of StorySteps representing a complete learning story.\n"
    "Immutable (frozen=True). List index of steps encodes chronological order.\ncreated_at must be UTC; "
    "closed_at is None for open stories.", _date("created_at", utc=True), _date("closed_at", optional=True, utc=True),
    _dicts("context", named=True), story_id=_Text, story_type=_Text, steps=list[StoryStep], created_at=datetime,
    closed_at=(Optional[datetime], None), context=_EmptyDict)
ValidationError = ValidationErrorDetail = create_model("ValidationErrorDetail", __module__=__name__,
    __config__=ConfigDict(strict=True), __doc__="Structured detail about a single Pydantic validation error.",
    field=(str, ...), message=(str, ...), value=(Optional[str], None), error_type=(str, ...))

def _create(model, arguments, *, timestamp="created_at", identifier=None):  # Bind only declared model fields.
    defaults = {identifier: lambda: str(uuid.uuid4()), timestamp: lambda: datetime.now(timezone.utc), "metadata": dict}
    return model(**{key: defaults[key]() if key in defaults and arguments[key] is None else arguments[key]
                    for key in model.model_fields})

def create_task_request(task_id: str, input_data: dict, metadata: dict = None, request_id: str = None,
                        created_at: datetime = None) -> TaskRequest:
    return _create(TaskRequest, locals(), identifier="request_id")

def create_task_response(request_id: str, task_id: str, output_data: dict, model_used: str,
        routing_decision: RoutingDecision, phase: Phase, confidence_at_decision: float, latency_ms: float,
        cost_incurred: Decimal, created_at: datetime = None, metadata: dict = None) -> TaskResponse:
    return _create(TaskResponse, locals())

def create_confidence_snapshot(task_id: str, score: float, sample_count: int, threshold_phase2: float,
        threshold_phase3: float, last_updated: datetime = None, trend: float = 0.0) -> ConfidenceSnapshot:
    if not 0.0 <= threshold_phase2 <= threshold_phase3 <= 1.0:
        raise ValueError("threshold_phase2 must be <= threshold_phase3 and both in [0.0, 1.0]")
    phase = tuple(Phase)[bisect_right((threshold_phase2, threshold_phase3), score)]
    return _create(ConfidenceSnapshot, locals(), timestamp="last_updated")

def create_budget_state(task_id: str, total_budget: Decimal, spent: Decimal, period: BudgetPeriod, request_count: int,
                        last_updated: datetime = None) -> BudgetState:
    if period.period_start >= period.period_end:
        raise ValueError("period_start must be before period_end")
    remaining = total_budget - spent
    is_exhausted = remaining <= 0
    return _create(BudgetState, locals(), timestamp="last_updated")

def record_cost(budget_state: BudgetState, cost: Decimal, timestamp: datetime = None) -> BudgetState:
    if cost < 0:
        raise ValueError("Cost to record must be non-negative")
    spent = budget_state.spent + cost
    remaining = budget_state.total_budget - spent
    return budget_state.model_copy(update=dict(
        spent=spent, remaining=remaining, is_exhausted=remaining <= 0, request_count=budget_state.request_count + 1,
        last_updated=datetime.now(timezone.utc) if timestamp is None else timestamp))

def create_audit_entry(request_id: str, task_id: str, routing_decision: RoutingDecision, model_used: str,
                       confidence_at_decision: float, phase: Phase, cost: Decimal, latency_ms: float,
                       fallback_triggered: bool, timestamp: datetime = None, sampling_probability: float = None,
                       error: str = None, metadata: dict = None) -> AuditEntry:
    return _create(AuditEntry, locals(), timestamp="timestamp")

def create_sampling_decision(request_id: str, task_id: str, decision: RoutingDecision, sampling_probability: float,
                             phase: Phase, confidence_at_decision: float, budget_remaining: Decimal, rationale: str,
                             decided_at: datetime = None) -> SamplingDecision:
    return _create(SamplingDecision, locals(), timestamp="decided_at")

def create_training_example(task_id: str, input_data: dict, output_data: dict, model_id: str, source_request_id: str,
        example_id: str = None, created_at: datetime = None, quality_score: float = None) -> TrainingExample:
    return _create(TrainingExample, locals(), identifier="example_id")

def create_comparison_pair(task_id: str, input_data: dict, remote_output: dict, local_output: dict,
                           remote_model_id: str, local_model_id: str, source_request_id: str, pair_id: str = None,
                           created_at: datetime = None, evaluation_result: EvaluationResult = None) -> ComparisonPair:
    if remote_model_id == local_model_id:
        raise ValueError("Remote and local model IDs must be different for a valid comparison")
    return _create(ComparisonPair, locals(), identifier="pair_id")

def create_model_version(model_id: str, path: str, validation_score: float, training_example_count: int,
                         is_active: bool, version_id: str = None, created_at: datetime = None,
                         promoted_at: datetime = None, parent_version_id: str = None) -> ModelVersion:
    created_at = datetime.now(timezone.utc) if created_at is None else created_at
    promoted_at = created_at if is_active and promoted_at is None else promoted_at
    return _create(ModelVersion, locals(), identifier="version_id")

def _get_model_class(model_type: str) -> type[BaseModel]:
    models = {model.__name__: model for model in (TaskRequest, TaskResponse, TrainingExample, ComparisonPair,
        ConfidenceSnapshot, BudgetPeriod, BudgetState, AuditEntry, SamplingDecision, ExactMatchResult, FuzzyMatchResult,
        SemanticSimilarityResult, LlmJudgeResult, CustomEvalResult, ModelVersion, StoryStep, Story)}
    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}")
    return models[model_type]

def serialize_model(model_instance: Any) -> str:
    if not isinstance(model_instance, BaseModel):
        raise TypeError("model_instance must be a Pydantic BaseModel")
    try:
        return model_instance.model_dump_json()
    except Exception as e:
        raise RuntimeError(f"Serialization error: {e}") from e

def deserialize_model(json_data: str, model_type: str) -> Any:
    model = _get_model_class(model_type)
    try:
        json.loads(json_data)
    except json.JSONDecodeError as e:
        raise ValueError("Input is not valid JSON") from e
    return model.model_validate_json(json_data)

def validate_model(data: dict, model_type: str) -> list:
    model = _get_model_class(model_type)
    try:
        model.model_validate(data, strict=False)
        return []
    except Exception as e:
        if not hasattr(e, "errors"):
            return [ValidationErrorDetail(field="unknown", message=str(e), value=None, error_type="validation_error")]
        return [ValidationErrorDetail(field=".".join(map(str, err.get("loc", ()))),
            message=err.get("msg", "Validation error"), value=str(err["input"]) if "input" in err else None,
            error_type=err.get("type", "unknown")) for err in e.errors()]

def get_model_json_schema(model_type: str) -> dict:
    return _get_model_class(model_type).model_json_schema()
