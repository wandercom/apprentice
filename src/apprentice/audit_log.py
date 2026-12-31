"""Audit log component for structured JSON logging of system decisions."""

import fcntl
import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from enum import Enum
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field, field_validator, ConfigDict

_PACT_KEY = "PACT:04bd77:audit_log"
_AUDIT_CHANNEL = "apprentice.audit"
logger = logging.getLogger(__name__)

# Only supply the contract default for a new channel. Leave application loggers alone.
if not any(child.name == _AUDIT_CHANNEL for child in logging.getLogger("apprentice").getChildren()):
    logging.getLogger(_AUDIT_CHANNEL).propagate = False


class PactFormatter(logging.Formatter):
    """Formatter that injects the PACT log key into every record."""

    def format(self, record):
        record.pact_key = _PACT_KEY
        return super().format(record)


def _log(level: str, msg: str, **kwargs) -> None:
    """Log with PACT key embedded for production traceability."""
    getattr(logger, level)(f"[{_PACT_KEY}] {msg}", **kwargs)


class EventType(str, Enum):
    """Closed enumeration of the 9 auditable system event types."""
    request_routed = "request_routed"
    training_example_stored = "training_example_stored"
    fine_tune_started = "fine_tune_started"
    fine_tune_completed = "fine_tune_completed"
    model_validated = "model_validated"
    model_promoted = "model_promoted"
    phase_transition = "phase_transition"
    budget_warning = "budget_warning"
    confidence_alert = "confidence_alert"


class AuditEntry(BaseModel):
    """Immutable (frozen) Pydantic v2 BaseModel representing a single auditable system decision."""
    model_config = ConfigDict(frozen=True)

    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?\+00:00$"
    )
    task_name: str = Field(min_length=1)
    event_type: EventType
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator('timestamp', mode='before')
    @classmethod
    def validate_timestamp(cls, v: Any) -> str:
        """Convert datetime to ISO 8601 UTC string if needed."""
        if isinstance(v, datetime):
            if v.tzinfo is None:
                raise ValueError("timestamp must be timezone-aware")
            return v.isoformat()
        return v

    def to_json_line(self) -> str:
        """Serialize to compact single-line JSON with recursively sorted keys."""
        try:
            row = json.loads(self.model_dump_json())
            return json.dumps(row, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as e:
            raise ValueError(f"Details dict contains non-JSON-serializable value: {e}")

    def __setattr__(self, name, value):
        """Override __setattr__ to enforce immutability with clear error."""
        if hasattr(self, '__pydantic_private__'):
            raise TypeError(f"Cannot set attribute '{name}' on frozen instance")
        object.__setattr__(self, name, value)


class AuditConfig(BaseModel):
    """Pydantic v2 BaseModel for audit logger configuration."""
    log_path: str = Field(min_length=1)
    log_level: str = "INFO"
    log_to_stdout: bool = False
    max_file_size_mb: int = 100
    backup_count: int = 5

    @field_validator('log_path')
    @classmethod
    def validate_log_path(cls, v: str) -> str:
        """Validate that log_path parent directory exists and is writable."""
        if not v or len(v.strip()) == 0:
            raise ValueError("log_path must be a non-empty string")

        path = Path(v)
        parent = path.parent

        if not parent.exists():
            raise ValueError(f"Parent directory does not exist: {parent}")

        if not os.access(parent, os.W_OK):
            raise ValueError(f"Parent directory is not writable: {parent}")

        return v


class AuditLogger(Protocol):
    """Protocol defining the abstract audit logging interface."""

    def log(self, entry: AuditEntry) -> None: ...
    def entries_by_task(self, task_name: str) -> list[AuditEntry]: ...
    def entries_by_type(self, event_type: EventType) -> list[AuditEntry]: ...
    def entries_in_range(self, start: str, end: str) -> list[AuditEntry]: ...


AuditEntryList = list[AuditEntry]


class JsonFormatter(logging.Formatter):
    """Custom formatter that outputs log records as JSON lines."""

    def format(self, record: logging.LogRecord) -> str:
        """Format the log record as a JSON line (the record.msg is already JSON)."""
        return record.msg


class _BatchLogger(logging.Logger):
    def isEnabledFor(self, level: int) -> bool:
        # logging.disable() only invalidates caches on registered loggers.
        return not self.disabled and self.manager.disable < level and level >= self.getEffectiveLevel()


class _AuditFileHandler(RotatingFileHandler):
    def emit(self, record):
        while True:
            with self._open() as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                # A writer ahead of us may have moved this file to a backup.
                try:
                    if not os.path.samefile(stream.fileno(), self.baseFilename):
                        continue
                except FileNotFoundError:
                    continue
                self.stream = stream
                try:
                    stream.seek(0, os.SEEK_END)
                    if self.shouldRollover(record) and stream.tell() and self.backupCount > 0:
                        self.stream = None  # Keep the lock until rotation finishes.
                        self.doRollover()
                        continue  # Lock the replacement before appending.
                    logging.FileHandler.emit(self, record)
                    return
                finally:
                    self.stream = None


class JsonLinesAuditLogger:
    """Append-only JSONL log with private batch handlers. Reserve .1, .2, … for backups."""

    def __init__(self, config: AuditConfig, event_dispatcher: Optional[Any] = None) -> None:
        """Construct a JsonLinesAuditLogger from an AuditConfig."""
        if not isinstance(config, AuditConfig):
            raise ValueError(f"Invalid AuditConfig: {config}")

        self.config = config
        self._event_dispatcher = event_dispatcher
        log_path = Path(config.log_path)
        # RotatingFileHandler replaces <path>.1 through <path>.N. Reserve these
        # names before opening a file, regardless of which batch starts first.
        if any(re.fullmatch(r"\.[1-9][0-9]*", p.suffix) for p in (log_path, log_path.resolve())):
            raise ValueError(f"Audit log path is reserved for rotation backups: {log_path}")
        parent = log_path.parent
        if not parent.exists():
            raise FileNotFoundError(f"Parent directory does not exist: {parent}")
        if not os.access(parent, os.W_OK):
            raise PermissionError(f"Cannot write to audit log path: {config.log_path}")

        # Validate append access now even though the handler opens each write separately.
        with log_path.open("a", encoding="utf-8"):
            pass

        log_level = getattr(logging, config.log_level.upper(), logging.INFO)
        self._logger = _BatchLogger(_AUDIT_CHANNEL, level=log_level)
        self._logger.parent = logging.getLogger("apprentice")
        self._logger.propagate = False

        max_bytes = config.max_file_size_mb * 1024 * 1024
        file_handler = _AuditFileHandler(
            config.log_path, maxBytes=max_bytes, backupCount=config.backup_count,
            encoding='utf-8', delay=True,
        )
        self._logger.addHandler(file_handler)
        if config.log_to_stdout:
            self._logger.addHandler(logging.StreamHandler(sys.stdout))
        json_formatter = JsonFormatter()
        for handler in self._logger.handlers:
            handler.setLevel(log_level)
            handler.setFormatter(json_formatter)

        _log('info', f"Initialized audit logger with log_path={config.log_path}")

    def log(self, entry: AuditEntry) -> None:
        """Synchronously append and flush accepted entries to the configured JSONL file."""
        try:
            json_line = entry.to_json_line()
            self._logger.info(json_line)
            for handler in self._logger.handlers:
                handler.flush()
            if self._event_dispatcher is not None:
                self._event_dispatcher.emit(entry)
        except ValueError as e:
            raise ValueError(f"Cannot serialize audit entry: {e}")
        except OSError as e:
            raise OSError(f"Failed to write audit entry: {e}")

    def _read_entries(self) -> list[AuditEntry]:
        """Read valid entries in file order and warn about corrupt lines."""
        log_path = Path(self.config.log_path)

        if not log_path.exists():
            raise FileNotFoundError(f"Audit log file not found: {self.config.log_path}")

        if not os.access(log_path, os.R_OK):
            raise PermissionError(f"Cannot read audit log file: {self.config.log_path}")

        entries = []

        with open(log_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                    entry = AuditEntry(**data)
                    entries.append(entry)
                except (json.JSONDecodeError, ValueError, TypeError) as e:
                    _log('warning', f"Skipping corrupted line {line_num}: {e}")
                    continue

        return entries

    def entries_by_task(self, task_name: str) -> AuditEntryList:
        """Query the audit log for all entries matching the given task_name."""
        if not task_name or len(task_name.strip()) == 0:
            raise ValueError("task_name must be non-empty")

        return [e for e in self._read_entries() if e.task_name == task_name]

    def entries_by_type(self, event_type: EventType) -> AuditEntryList:
        """Query the audit log for all entries matching the given event_type."""
        if not isinstance(event_type, EventType):
            raise ValueError(
                f"Invalid event type: {event_type}. "
                f"Must be one of the 9 defined EventType variants."
            )

        return [e for e in self._read_entries() if e.event_type == event_type]

    def entries_in_range(self, start: str, end: str) -> AuditEntryList:
        """Query the audit log for all entries with timestamps in [start, end]."""
        def parse_bound(name: str, value: str) -> datetime:
            message = f"{name} must be a timezone-aware UTC datetime in ISO 8601 format"
            try:
                bound = datetime.fromisoformat(value)
            except (ValueError, TypeError) as exc:
                raise ValueError(message) from exc
            if bound.tzinfo is None:
                raise ValueError(message)
            return bound

        start_dt = parse_bound("start", start)
        end_dt = parse_bound("end", end)
        if start_dt > end_dt:
            raise ValueError(f"start must be <= end; got start={start}, end={end}")

        result = []
        for entry in self._read_entries():
            try:
                entry_dt = datetime.fromisoformat(entry.timestamp)
                if start_dt <= entry_dt <= end_dt:
                    result.append(entry)
            except (ValueError, TypeError):
                continue

        return result


__all__ = ["EventType", "AuditEntry", "AuditConfig", "AuditLogger", "JsonLinesAuditLogger", "AuditEntryList"]
