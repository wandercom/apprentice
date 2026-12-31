"""Audit log component for structured JSON logging of system decisions."""

import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from enum import Enum
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Lock
from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field, field_validator, ConfigDict

try:
    import fcntl
except ImportError:
    fcntl = None

_PACT_KEY = "PACT:04bd77:audit_log"
_AUDIT_CHANNEL = "apprentice.audit"


class PactFormatter(logging.Formatter):
    """Formatter that injects the PACT log key into every record."""

    def format(self, record):
        record.pact_key = _PACT_KEY
        return super().format(record)


def _log(level: str, msg: str, **kwargs) -> None:
    """Log with PACT key embedded for production traceability."""
    getattr(logging.getLogger(__name__), level)(f"[{_PACT_KEY}] {msg}", **kwargs)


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
        if not v.strip():
            raise ValueError("log_path must be a non-empty string")
        parent = Path(v).parent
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
    def format(self, record: logging.LogRecord) -> str:
        """The batch has already serialized the message to JSON."""
        return record.msg


class _BatchLogger(logging.Logger):
    def __init__(self, level: int):
        super().__init__(_AUDIT_CHANNEL, level)
        self.parent = logging.getLogger("apprentice")
        self.propagate = False
        # A placeholder also means the application already uses a child channel.
        if self.name not in self.manager.loggerDict:
            logging.getLogger(self.name).propagate = False
        channel = logging.getLogger(self.name)
        self.addFilter(lambda record: not channel.disabled and channel.filter(record))

    def isEnabledFor(self, level: int) -> bool:
        # logging.disable() only invalidates caches on registered loggers.
        return not self.disabled and self.manager.disable < level and level >= self.getEffectiveLevel()


class _AuditFileHandler(RotatingFileHandler):
    _opening = Lock()

    def __init__(self, config: AuditConfig):
        super().__init__(
            config.log_path, maxBytes=config.max_file_size_mb * 1024 * 1024,
            backupCount=config.backup_count, encoding="utf-8", delay=True,
        )
        self.path = Path(self.baseFilename).resolve()
        # Logging holds named handlers weakly. Share only the lock for a live
        # destination, and reject actual backup collisions in either open order.
        with self._opening:
            for name in logging.getHandlerNames():
                other = logging.getHandlerByName(name)
                if not isinstance(other, _AuditFileHandler):
                    continue
                if self.path == other.path:
                    self.lock = other.lock
                if self._backs_up_to(other) or other._backs_up_to(self):
                    raise ValueError(f"Audit log path conflicts with a rotation backup: {self.path}")
            with self.lock, self._open():  # Register only after verifying append access.
                self.name = f"{_AUDIT_CHANNEL}.{id(self)}"

    def _backs_up_to(self, other) -> bool:
        for path in (Path(other.baseFilename), other.path):
            slot = path.suffix[1:]
            if self.maxBytes > 0 and re.fullmatch("[1-9][0-9]*", slot) and int(slot) <= self.backupCount:
                if Path(self.baseFilename + path.suffix).resolve() == other.path:
                    return True
        return False

    def emit(self, record):
        while True:
            with self._open() as stream:
                if fcntl is not None:
                    fcntl.flock(stream, fcntl.LOCK_EX)
                    # Another process may have moved this file to a backup.
                    try:
                        if not os.path.samefile(stream.fileno(), self.baseFilename):
                            continue
                    except FileNotFoundError:
                        continue
                self.stream = stream
                try:
                    stream.seek(0, os.SEEK_END)
                    if self.shouldRollover(record) and stream.tell() and self.backupCount > 0:
                        self.stream = None
                        if fcntl is None:
                            stream.close()  # Windows cannot rename an open file.
                        self.doRollover()
                        continue  # Lock the replacement before appending.
                    logging.FileHandler.emit(self, record)
                    return
                finally:
                    self.stream = None


class JsonLinesAuditLogger:
    """Append-only JSONL log with private batch handlers."""

    def __init__(self, config: AuditConfig, event_dispatcher: Optional[Any] = None) -> None:
        if not isinstance(config, AuditConfig):
            raise ValueError(f"Invalid AuditConfig: {config}")
        self.config = config
        self._event_dispatcher = event_dispatcher
        parent = Path(config.log_path).parent
        if not parent.exists():
            raise FileNotFoundError(f"Parent directory does not exist: {parent}")
        if not os.access(parent, os.W_OK):
            raise PermissionError(f"Cannot write to audit log path: {config.log_path}")

        file_handler = _AuditFileHandler(config)
        self._log_path = Path(file_handler.baseFilename)
        log_level = getattr(logging, config.log_level.upper(), logging.INFO)
        self._logger = _BatchLogger(log_level)
        self._logger.addHandler(file_handler)
        if config.log_to_stdout:
            self._logger.addHandler(logging.StreamHandler(sys.stdout))
        for handler in self._logger.handlers:
            handler.setLevel(log_level)
            handler.setFormatter(JsonFormatter())
        _log('info', f"Initialized audit logger with log_path={config.log_path}")

    def log(self, entry: AuditEntry) -> None:
        """Synchronously append and flush accepted entries to the configured JSONL file."""
        try:
            self._logger.info(entry.to_json_line())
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
        if not self._log_path.exists():
            raise FileNotFoundError(f"Audit log file not found: {self._log_path}")
        if not os.access(self._log_path, os.R_OK):
            raise PermissionError(f"Cannot read audit log file: {self._log_path}")
        entries = []
        with self._log_path.open(encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if line:
                    try:
                        entries.append(AuditEntry(**json.loads(line)))
                    except (ValueError, TypeError) as e:
                        _log('warning', f"Skipping corrupted line {line_num}: {e}")
        return entries

    def entries_by_task(self, task_name: str) -> AuditEntryList:
        """Query the audit log for all entries matching the given task_name."""
        if not task_name or not task_name.strip():
            raise ValueError("task_name must be non-empty")
        return [e for e in self._read_entries() if e.task_name == task_name]

    def entries_by_type(self, event_type: EventType) -> AuditEntryList:
        """Query the audit log for all entries matching the given event_type."""
        if not isinstance(event_type, EventType):
            raise ValueError(f"Invalid event type: {event_type}. Must be one of the 9 defined EventType variants.")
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
