"""Integration tests for WOS HTTP endpoints in serve.py."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from apprentice import Apprentice, build_from_config
from apprentice.cli.serve import ApprenticeServer, SecurityConfig
from apprentice.confidence_engine import ConfidenceEngine
from apprentice.config_loader import ConfigValidationError
from apprentice.evaluators import StructuredMatchEvaluator
from apprentice.package_runtime import PackageRuntimeState
from apprentice.skill_package import SkillPackage


def _build_mock_apprentice():
    """Build a mock Apprentice with all required components."""
    a = MagicMock()
    a._running = True
    a._start_time_utc = None
    a._skill_package = None
    a._package_runtime_state = None
    a._package_registry_store = None
    a._tool_preflight_client = None

    # Training data store
    a._training_data_store = MagicMock()
    a._training_data_store.add_example = MagicMock()

    # Audit log
    a._audit_log = MagicMock()
    a._audit_log.log = AsyncMock()

    # Confidence engine
    a._confidence_engine = MagicMock()
    a._confidence_engine.record_comparison = MagicMock()
    a._confidence_engine.labeled_match_fields.return_value = None
    snap = MagicMock()
    snap.correlation_score = 0.85
    snap.phase = "COACHING"
    a._confidence_engine.get_snapshot = MagicMock(return_value=snap)

    # Task registry
    a._task_registry = MagicMock()
    a._task_registry.task_names = {"guest_response", "refund_handling"}

    # Run method
    response = MagicMock()
    response.output = {"text": "recommended response"}
    response.task_name = "guest_response"
    response.source = MagicMock(value="remote")
    response.status = MagicMock(value="success")
    response.request_id = "test-req-1"
    response.duration_ms = 42.0
    response.metadata = MagicMock(
        model_id="test-model",
        cost_usd=0.001,
        fallback_used=False,
    )
    a.run = AsyncMock(return_value=response)

    return a


async def _send_request(server, method, path, body=None, headers=None):
    """Simulate an HTTP request to the server."""
    # Build raw HTTP request
    header_lines = []
    if headers:
        for k, v in headers.items():
            header_lines.append(f"{k}: {v}")

    body_str = ""
    if body is not None:
        body_str = json.dumps(body) if isinstance(body, dict) else body
        header_lines.append(f"Content-Length: {len(body_str)}")
        header_lines.append("Content-Type: application/json")

    raw = f"{method} {path} HTTP/1.1\r\n"
    raw += "\r\n".join(header_lines)
    raw += f"\r\n\r\n{body_str}"

    # Mock reader/writer
    reader = AsyncMock()
    reader.read = AsyncMock(return_value=raw.encode("utf-8"))

    writer = MagicMock()
    writer.get_extra_info = MagicMock(return_value=("127.0.0.1", 12345))
    writer.write = MagicMock()
    writer.drain = AsyncMock()
    writer.close = MagicMock()
    writer.wait_closed = AsyncMock()

    await server._handle_connection(reader, writer)

    # Parse response
    calls = writer.write.call_args_list
    if not calls:
        return None, None

    response_bytes = calls[0][0][0]
    response_text = response_bytes.decode("utf-8")

    # Split headers and body
    parts = response_text.split("\r\n\r\n", 1)
    status_line = parts[0].split("\r\n")[0]
    status_code = int(status_line.split(" ")[1])
    body_text = parts[1] if len(parts) > 1 else ""

    return status_code, json.loads(body_text) if body_text else None


# ---------------------------------------------------------------------------
# Event endpoint tests
# ---------------------------------------------------------------------------


class TestEventsEndpoint:
    """Tests for POST /v1/events."""

    @pytest.fixture
    def server(self):
        apprentice = _build_mock_apprentice()
        return ApprenticeServer(apprentice, pipeline_interval=9999)

    async def test_valid_event_returns_200(self, server):
        status, body = await _send_request(server, "POST", "/v1/events", {
            "event_type": "message_sent",
            "conversation_id": "conv-123",
            "agent_id": "agent-1",
            "organization_id": "org-1",
            "timestamp": "2024-01-01T00:00:00Z",
            "payload": {"message_id": "msg-1"},
        })
        assert status == 200
        assert body["status"] == "accepted"

    async def test_malformed_json_returns_400(self, server):
        status, body = await _send_request(server, "POST", "/v1/events", "not json")
        assert status == 400

    async def test_fire_and_forget_on_internal_error(self):
        """Events should return 200 even when handler errors internally."""
        broken = _build_mock_apprentice()
        broken._training_data_store = None
        broken._audit_log = MagicMock()
        broken._audit_log.log = AsyncMock(side_effect=RuntimeError("boom"))
        server = ApprenticeServer(broken, pipeline_interval=9999)

        status, body = await _send_request(server, "POST", "/v1/events", {
            "event_type": "task_created",
            "conversation_id": "conv-1",
            "timestamp": "2024-01-01T00:00:00Z",
        })
        assert status == 200
        assert body["status"] == "accepted"

    async def test_minimal_event_accepted(self, server):
        """Event with only required fields should be accepted."""
        status, body = await _send_request(server, "POST", "/v1/events", {
            "event_type": "agent_assigned",
            "conversation_id": "c-1",
            "timestamp": "2024-01-01T00:00:00Z",
        })
        assert status == 200


# ---------------------------------------------------------------------------
# Feedback endpoint tests
# ---------------------------------------------------------------------------


class TestFeedbackEndpoint:
    """Tests for POST /v1/feedback."""

    @pytest.fixture
    def server(self):
        apprentice = _build_mock_apprentice()
        return ApprenticeServer(apprentice, pipeline_interval=9999)

    async def test_valid_feedback_returns_200(self, server):
        status, body = await _send_request(server, "POST", "/v1/feedback", {
            "request_id": "req-1",
            "skill": "guest_response",
            "feedback_type": "accept",
        })
        assert status == 200
        assert body["status"] == "recorded"
        assert body["match_score"] == 1.0

    async def test_reject_feedback(self, server):
        status, body = await _send_request(server, "POST", "/v1/feedback", {
            "request_id": "req-2",
            "skill": "refund_handling",
            "feedback_type": "reject",
        })
        assert status == 200
        assert body["match_score"] == 0.0

    async def test_edit_feedback(self, server):
        status, body = await _send_request(server, "POST", "/v1/feedback", {
            "request_id": "req-3",
            "skill": "ticket_triage",
            "feedback_type": "edit",
            "edited_output": {"text": "revised"},
        })
        assert status == 200
        assert body["match_score"] == 0.5

    async def test_malformed_json_returns_400(self, server):
        status, body = await _send_request(server, "POST", "/v1/feedback", "{bad")
        assert status == 400


# ---------------------------------------------------------------------------
# Recommendations endpoint tests
# ---------------------------------------------------------------------------


class TestRecommendationsEndpoint:
    """Tests for POST /v1/recommendations."""

    @pytest.fixture
    def server(self):
        apprentice = _build_mock_apprentice()
        return ApprenticeServer(apprentice, pipeline_interval=9999)

    async def test_valid_recommend_returns_200(self, server):
        status, body = await _send_request(server, "POST", "/v1/recommendations", {
            "skill": "guest_response",
            "context": {"conversation_id": "conv-1", "message": "hello"},
            "request_id": "req-1",
        })
        assert status == 200
        assert body["skill_name"] == "guest_response"
        assert body["recommendation_id"] == "req-1"
        assert body["confidence"] == 0.85

    async def test_recommend_without_request_id(self, server):
        status, body = await _send_request(server, "POST", "/v1/recommendations", {
            "skill": "refund_handling",
            "context": {},
        })
        assert status == 200
        assert body["recommendation_id"]  # auto-generated

    async def test_recommend_run_error_returns_503(self):
        apprentice = _build_mock_apprentice()
        apprentice.run = AsyncMock(side_effect=RuntimeError("model unavailable"))
        server = ApprenticeServer(apprentice, pipeline_interval=9999)

        status, body = await _send_request(server, "POST", "/v1/recommendations", {
            "skill": "guest_response",
            "context": {},
        })
        assert status == 503

    async def test_malformed_json_returns_400(self, server):
        status, body = await _send_request(server, "POST", "/v1/recommendations", "{{bad")
        assert status == 400


# ---------------------------------------------------------------------------
# Skills endpoint tests
# ---------------------------------------------------------------------------


class TestSkillsEndpoint:
    """Tests for GET /v1/skills."""

    @pytest.fixture
    def server(self):
        apprentice = _build_mock_apprentice()
        return ApprenticeServer(apprentice, pipeline_interval=9999)

    async def test_list_skills_returns_200(self, server):
        status, body = await _send_request(server, "GET", "/v1/skills")
        assert status == 200
        assert "skills" in body
        assert "timestamp" in body
        assert len(body["skills"]) == 2
        names = {s["name"] for s in body["skills"]}
        assert names == {"guest_response", "refund_handling"}

    async def test_list_skills_uses_registered_skill_package(self):
        apprentice = _build_mock_apprentice()
        apprentice._skill_package = SkillPackage(
            package_id="example.support",
            skills=[
                {
                    "name": "classify_ticket",
                    "description": "Classify tickets.",
                    "methods": [{"name": "run", "kind": "http", "target": "/v1/run"}],
                    "actions": [{"name": "propose_classification"}],
                    "outcomes": [{"name": "accepted"}],
                }
            ],
        )
        server = ApprenticeServer(apprentice, pipeline_interval=9999)

        status, body = await _send_request(server, "GET", "/v1/skills")

        assert status == 200
        assert body["skills"][0]["name"] == "classify_ticket"
        assert body["skills"][0]["methods"][0]["target"] == "/v1/run"


class TestSkillPackageEndpoint:
    async def test_skill_package_endpoint_returns_registered_package(self):
        apprentice = _build_mock_apprentice()
        apprentice._skill_package = SkillPackage(
            package_id="example.support",
            skills=[{"name": "classify_ticket"}],
        )
        server = ApprenticeServer(apprentice, pipeline_interval=9999)

        status, body = await _send_request(server, "GET", "/v1/skill-package")

        assert status == 200
        assert body["package_id"] == "example.support"

    async def test_packaged_event_maps_to_training_example(self):
        apprentice = _build_mock_apprentice()
        apprentice._skill_package = SkillPackage(
            package_id="example.support",
            skills=[{"name": "classify_ticket"}],
            event_mappings=[
                {
                    "event_type": "ticket.classified",
                    "skill": "classify_ticket",
                    "input_path": "payload.input",
                    "output_path": "payload.output",
                    "subject_path": "payload.ticket_id",
                }
            ],
        )
        server = ApprenticeServer(apprentice, pipeline_interval=9999)

        status, body = await _send_request(server, "POST", "/v1/events", {
            "event_type": "ticket.classified",
            "timestamp": "2026-05-03T22:00:00Z",
            "payload": {
                "ticket_id": "ticket-1",
                "input": {"text": "card declined"},
                "output": {"category": "billing"},
            },
        })

        assert status == 200
        assert body["mapped"] is True
        assert body["skill"] == "classify_ticket"
        apprentice._training_data_store.add_example.assert_called_once()

    async def test_constraint_check_uses_registered_package(self):
        apprentice = _build_mock_apprentice()
        apprentice._skill_package = SkillPackage(
            package_id="example.support",
            skills=[
                {
                    "name": "classify_ticket",
                    "constraints": [
                        {
                            "name": "has_text",
                            "kind": "hard",
                            "expression": "not_empty(input.text)",
                        }
                    ],
                    "actions": [
                        {
                            "name": "propose_classification",
                            "constraints": ["has_text"],
                        }
                    ],
                }
            ],
        )
        server = ApprenticeServer(apprentice, pipeline_interval=9999)

        status, body = await _send_request(server, "POST", "/v1/constraints/check", {
            "skill": "tenant-1:classify_ticket",
            "action": "propose_classification",
            "input": {"text": ""},
        })

        assert status == 200
        assert body["allowed"] is False
        assert body["violations"][0]["name"] == "has_text"

    async def test_run_blocks_on_hard_package_constraint(self):
        apprentice = _build_mock_apprentice()
        apprentice._skill_package = SkillPackage(
            package_id="example.support",
            skills=[
                {
                    "name": "classify_ticket",
                    "methods": [{"name": "run", "kind": "http", "target": "/v1/run"}],
                    "constraints": [
                        {
                            "name": "has_text",
                            "kind": "hard",
                            "expression": "not_empty(input.text)",
                        }
                    ],
                    "actions": [
                        {
                            "name": "propose_classification",
                            "constraints": ["has_text"],
                        }
                    ],
                }
            ],
        )
        server = ApprenticeServer(apprentice, pipeline_interval=9999)

        status, body = await _send_request(server, "POST", "/v1/run", {
            "skill": "tenant-1:classify_ticket",
            "method": "run",
            "action": "propose_classification",
            "input": {"text": ""},
        })

        assert status == 422
        assert body["status"] == "blocked"
        assert body["violations"][0]["name"] == "has_text"
        apprentice.run.assert_not_called()

    async def test_labeled_example_accepts_tenant_qualified_skill(self):
        apprentice = _build_mock_apprentice()
        apprentice._skill_package = SkillPackage(
            package_id="example.support",
            skills=[{"name": "classify_ticket"}],
        )
        apprentice._package_runtime_state = PackageRuntimeState()
        server = ApprenticeServer(apprentice, pipeline_interval=9999)

        status, body = await _send_request(server, "POST", "/v1/labeled-examples", {
            "skill": "tenant-1:classify_ticket",
            "request_id": "action-1",
            "input": {"text": "card declined"},
            "draft_output": {"category": "technical"},
            "final_output": {"category": "billing"},
            "feedback_type": "edit",
        })

        assert status == 200
        assert body["status"] == "recorded"
        assert body["match_score"] == 0.5
        apprentice._training_data_store.add_example.assert_called_once()

        status, status_body = await _send_request(server, "GET", "/v1/status")
        package_tasks = [task for task in status_body["tasks"] if task.get("task_name") == "tenant-1:classify_ticket"]
        assert status == 200
        assert package_tasks[0]["confidence"] == 0.5

    @pytest.mark.parametrize("name", ["tenant-1:classify_ticket", "org-1:tenant-1:classify_ticket"])
    async def test_a_labeled_example_is_scored_and_reported_under_any_prefix(self, tmp_path, monkeypatch, name):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "made-up")
        example = Path(__file__).resolve().parents[1] / "examples" / "apprentice.yaml"
        config = yaml.safe_load(example.read_text())
        package = tmp_path / "package.yaml"
        package.write_text(yaml.safe_dump({"package_id": "example.support", "skills": [{"name": "classify_ticket"}]}))
        config["skill_package"] = {"path": str(package)}
        (tmp_path / "apprentice.yaml").write_text(yaml.safe_dump(config))
        apprentice = await build_from_config(str(tmp_path / "apprentice.yaml"))
        async with apprentice:
            server = ApprenticeServer(apprentice, pipeline_interval=9999)
            status, _ = await _send_request(server, "POST", "/v1/labeled-examples", {
                "skill": name, "input": {"text": "card declined"},
                "draft_output": {"category": "billing", "priority": "1"},
                "final_output": {"category": "billing", "priority": "2"},
                "feedback_type": "accept",
            })
            assert status == 200
            engine = apprentice._confidence_engine.get_snapshot(name, 1, False).correlation_score
            _, body = await _send_request(server, "GET", "/v1/status")
            phase = (await apprentice.status(name)).phase.value

        [reported] = [task for task in body["tasks"] if task["task_name"] == name]
        assert engine is not None and engine < 1
        # The person pressed "accept", which alone would read as 1.0.
        assert reported["confidence"] == engine
        assert reported["phase"] == phase

    async def test_a_top_score_is_reported_and_the_remote_model_still_answers(self, tmp_path, monkeypatch):
        """The average score alone doesn't hand over work, and the status says who answers."""
        from apprentice import phase_manager
        from apprentice.router import Phase

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "made-up")
        monkeypatch.setattr(phase_manager, "_global_manager", None)
        example = Path(__file__).resolve().parents[1] / "examples" / "apprentice.yaml"
        config = yaml.safe_load(example.read_text())
        config.pop("skill_package", None)
        (tmp_path / "apprentice.yaml").write_text(yaml.safe_dump(config))
        apprentice = await build_from_config(str(tmp_path / "apprentice.yaml"))
        name = config["tasks"][0]["task_name"]
        async with apprentice:
            apprentice._local_client.health = AsyncMock(return_value=SimpleNamespace(is_ready=True))
            apprentice._training_data_store.get_example_count = lambda task: SimpleNamespace(total=10_000)
            for _ in range(5):
                apprentice._confidence_engine.record_comparison(name, "{}", '{"a": 1}', '{"a": 1}')
            server = ApprenticeServer(apprentice, pipeline_interval=9999)
            _, body = await _send_request(server, "GET", "/v1/status")
            routed = await apprentice._router.confidence_engine.get_phase_context(name)

        [reported] = [task for task in body["tasks"] if task["task_name"] == name]
        assert reported["score_phase"] == "AUTONOMOUS"
        assert reported["phase"] == "bootstrapping"
        assert routed.phase == Phase.PHASE_1

    async def test_one_task_without_a_status_does_not_hide_the_others(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "made-up")
        example = Path(__file__).resolve().parents[1] / "examples" / "apprentice.yaml"
        config = yaml.safe_load(example.read_text())
        package = tmp_path / "package.yaml"
        package.write_text(yaml.safe_dump({"package_id": "example.support", "skills": [{"name": "classify_ticket"}]}))
        config["skill_package"] = {"path": str(package)}
        (tmp_path / "apprentice.yaml").write_text(yaml.safe_dump(config))
        apprentice = await build_from_config(str(tmp_path / "apprentice.yaml"))
        async with apprentice:
            server = ApprenticeServer(apprentice, pipeline_interval=9999)
            for name in ("bad:classify_ticket", "good:classify_ticket"):
                await _send_request(server, "POST", "/v1/labeled-examples", {
                    "skill": name, "input": {"text": "card declined"},
                    "draft_output": {"category": "billing"}, "final_output": {"category": "billing"},
                })
            real = apprentice.status

            async def status_of(name):
                if name.startswith("bad:"):
                    raise RuntimeError("no record")
                return await real(name)

            apprentice.status = status_of
            status, body = await _send_request(server, "GET", "/v1/status")

        assert status == 200
        tasks = {task["task_name"]: task for task in body["tasks"]}
        assert tasks["bad:classify_ticket"] == {"task_name": "bad:classify_ticket", "error": "unavailable"}
        assert tasks["good:classify_ticket"]["confidence"] == 1.0

    async def test_package_registry_endpoint_returns_compact_metadata(self):
        apprentice = _build_mock_apprentice()
        apprentice._skill_package = SkillPackage(
            package_id="example.support",
            skills=[
                {
                    "name": "classify_ticket",
                    "methods": [{"name": "run", "kind": "http", "target": "/v1/run"}],
                    "tools": [{"name": "ticket_lookup", "kind": "http", "target": "https://example.local"}],
                    "evaluators": [{"name": "json_match", "kind": "json_schema"}],
                    "artifacts": [{"name": "ticket_text", "modality": "text", "path": "input.text"}],
                }
            ],
        )
        server = ApprenticeServer(apprentice, pipeline_interval=9999)

        status, body = await _send_request(server, "GET", "/v1/package-registry")

        assert status == 200
        assert body["package_id"] == "example.support"
        assert body["schema_version"] == 1
        assert body["skills"][0]["tools"] == ["ticket_lookup"]
        assert body["skills"][0]["evaluators"] == ["json_match"]

    async def test_tools_endpoint_returns_runtime_resolved_tools(self):
        apprentice = _build_mock_apprentice()
        apprentice._skill_package = SkillPackage(
            package_id="example.support",
            runtime={
                "tool_endpoint_overrides": {
                    "ticket_lookup": "https://prod.example/tickets/{ticket_id}",
                }
            },
            skills=[
                {
                    "name": "classify_ticket",
                    "tools": [
                        {
                            "name": "ticket_lookup",
                            "kind": "http",
                            "target": "https://dev.example/tickets/{ticket_id}",
                        }
                    ],
                }
            ],
        )
        server = ApprenticeServer(apprentice, pipeline_interval=9999)

        status, body = await _send_request(server, "GET", "/v1/tools")

        assert status == 200
        assert body["tools"][0]["skill"] == "classify_ticket"
        assert body["tools"][0]["target"] == "https://prod.example/tickets/{ticket_id}"

    async def test_tool_call_is_blocked_without_preflight(self):
        apprentice = _build_mock_apprentice()
        apprentice._skill_package = SkillPackage(
            package_id="example.support",
            skills=[
                {
                    "name": "classify_ticket",
                    "tools": [
                        {
                            "name": "custom_lookup",
                            "kind": "mcp",
                            "target": "tools/custom_lookup",
                        }
                    ],
                }
            ],
        )
        server = ApprenticeServer(apprentice, pipeline_interval=9999)

        status, body = await _send_request(server, "POST", "/v1/tools/call", {
            "skill": "classify_ticket",
            "tool": "custom_lookup",
            "input": {"ticket_id": "ticket-1"},
        })

        assert status == 200
        assert body["status"] == "blocked"

    async def test_evaluator_run_scores_builtin_match(self):
        apprentice = _build_mock_apprentice()
        apprentice._skill_package = SkillPackage(
            package_id="example.support",
            skills=[
                {
                    "name": "classify_ticket",
                    "evaluators": [{"name": "json_match", "kind": "json_schema"}],
                }
            ],
        )
        server = ApprenticeServer(apprentice, pipeline_interval=9999)

        status, body = await _send_request(server, "POST", "/v1/evaluators/run", {
            "skill": "classify_ticket",
            "evaluator": "json_match",
            "candidate": {"category": "billing"},
            "reference": {"category": "billing"},
        })

        assert status == 200
        assert body["status"] == "ok"
        assert body["score"] == 1.0


# ---------------------------------------------------------------------------
# Auth tests
# ---------------------------------------------------------------------------


class TestAuth:
    """Test authentication on WOS endpoints."""

    async def test_events_with_api_key_auth(self):
        apprentice = _build_mock_apprentice()
        security = SecurityConfig(auth_mode="api-key", api_key="test-secret")
        server = ApprenticeServer(apprentice, pipeline_interval=9999, security=security)

        # Without auth: 401
        status, _ = await _send_request(server, "POST", "/v1/events", {
            "event_type": "message_sent",
            "conversation_id": "c-1",
            "timestamp": "2024-01-01T00:00:00Z",
        })
        assert status == 401

        # With auth: 200
        status, body = await _send_request(server, "POST", "/v1/events", {
            "event_type": "message_sent",
            "conversation_id": "c-1",
            "timestamp": "2024-01-01T00:00:00Z",
        }, headers={"Authorization": "Bearer test-secret"})
        assert status == 200

    async def test_health_bypasses_auth(self):
        apprentice = _build_mock_apprentice()
        security = SecurityConfig(auth_mode="api-key", api_key="test-secret")
        server = ApprenticeServer(apprentice, pipeline_interval=9999, security=security)

        status, _ = await _send_request(server, "GET", "/health")
        assert status == 200


def _example_config():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "examples/apprentice.yaml").read_text())
    cfg["provider"].update(api_base_url="https://remote.invalid", api_key="", model="remote")
    cfg["local_model"].update(endpoint="http://local.invalid", model_name="local")
    cfg["finetuning"]["model_base"] = "local"
    cfg.pop("skill_package", None)
    return cfg


def _shape_config(strict, *, primary="structured_match", secondary=None):
    cfg = _example_config()
    if strict is None:
        del cfg["strict_structured_match"]
    else:
        cfg["strict_structured_match"] = strict
    task = cfg["tasks"][0]
    task["task_name"] = "shape"
    task["output_schema"] = [{"name": key, "type": "number", "required": key != "e"} for key in "abcde"]
    task["evaluators"] = [{"type": primary, "match_fields": [{"name": key} for key in "abcd"]}]
    if secondary:
        task["evaluators"].append({"type": secondary, "match_fields": [{"name": "e"}]})
    return cfg


def _build_example(tmp_path, monkeypatch, cfg):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("apprentice.factory.os", SimpleNamespace(environ={}))
    monkeypatch.setattr("apprentice.remote_api_client.create_remote_client", MagicMock())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    apprentice = asyncio.run(build_from_config(str(path)))
    apprentice._training_data_store = MagicMock(wraps=apprentice._training_data_store)
    return apprentice


def _check_score(apprentice, body, expected, route="/v1/labeled-examples"):
    """Exercise the real engine and inspect the comparison recorded by the HTTP handler."""
    server = ApprenticeServer(apprentice, pipeline_interval=9999)
    engine = apprentice._confidence_engine
    with patch.object(engine, "record_comparison", wraps=engine.record_comparison) as record:
        status, _ = asyncio.run(_send_request(server, "POST", route, body))
    task = (json.loads(body) if isinstance(body, str) else body)["skill"]
    snapshot = engine.get_snapshot(task, 1, False)
    comparisons = 0 if expected is None else 1
    assert status == (400 if expected is None else 200)
    assert snapshot.correlation_score == expected
    assert snapshot.sample_count == record.call_count == comparisons
    store = apprentice._training_data_store
    stored = comparisons if route == "/v1/labeled-examples" else 0
    assert store.add_example.call_count == store.get_example_count(task).total == stored
    return record.call_args.kwargs if record.called else None


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("task", ["shape", "group:shape"])
def test_labeled_example_structured_score(tmp_path, monkeypatch, strict, task):
    apprentice = _build_example(tmp_path, monkeypatch, _shape_config(strict))
    draft = {"a": 1, "b": 2, "c": 3, "d": 4}
    final = {**draft, "d": 5}
    body = {"skill": task, "draft_output": draft, "final_output": final}
    args = _check_score(apprentice, body, 0.75 if strict else 1.0)
    assert args.get("labeled_example", False) is strict
    if strict:
        assert args["local_fields"] == draft
        assert args["remote_fields"] == final
    else:
        assert "local_fields" not in args and "remote_fields" not in args


@pytest.mark.parametrize("fields", [{}, {"match_fields": []}])
def test_strict_startup_names_task_without_fields(tmp_path, monkeypatch, fields):
    cfg = _shape_config(True)
    cfg["tasks"][0]["evaluators"] = [{"type": "structured_match", **fields}]
    with pytest.raises(ConfigValidationError, match="shape.*match_fields"):
        _build_example(tmp_path, monkeypatch, cfg)


def test_strict_labeled_example_preserves_decimal_precision(tmp_path, monkeypatch):
    apprentice = _build_example(tmp_path, monkeypatch, _shape_config(True))
    # Send raw JSON so the client cannot round the two numbers before the POST.
    body = (
        '{"skill":"shape","draft_output":{"a":1,"b":2,"c":3,"d":9007199254740992.0},'
        '"final_output":{"a":1,"b":2,"c":3,"d":9007199254740993.0}}'
    )
    args = _check_score(apprentice, body, 0.75)
    assert args["local_fields"]["d"] == 9007199254740992
    assert args["remote_fields"]["d"] == 9007199254740993


@pytest.mark.parametrize(
    ("strict", "groups", "expected"),
    [
        (True, [["category"], ["priority"]], 1.0),
        (True, [["priority"], ["category"]], 0.0),
        (True, [["category", "priority"]], 0.5),
        (True, [["category"], ["category", "priority"]], 1.0),
        (False, [["category"], ["priority"]], 1.0),
    ],
)
def test_labeled_structured_evaluators(tmp_path, monkeypatch, strict, groups, expected):
    cfg = _example_config()
    cfg["strict_structured_match"] = strict
    cfg["tasks"][0]["evaluators"] = [
        {"type": "structured_match", "match_fields": [{"name": name} for name in group]} for group in groups
    ]
    answer = {"category": "billing"}
    body = {"skill": "classify_ticket", "draft_output": answer, "final_output": answer}
    _check_score(_build_example(tmp_path, monkeypatch, cfg), body, expected)


@pytest.mark.parametrize(
    "primary, draft, final, expected",
    [
        ("structured_match", {}, {}, 1.0),
        ("structured_match", {"e": 1}, {"e": 2}, 1.0),
        ("structured_match", {"e": 1}, {"d": 5, "e": 1}, 0.75),
        ("exact_match", {}, {}, 1.0),
        ("exact_match", {"e": 1}, {"d": 5, "e": 1}, 0.0),
    ],
)
def test_secondary_structured_evaluator(tmp_path, monkeypatch, primary, draft, final, expected):
    cfg = _shape_config(True, primary=primary, secondary="structured_match")
    answer = {"a": 1, "b": 2, "c": 3, "d": 4}
    body = {"skill": "shape", "draft_output": answer | draft, "final_output": answer | final}
    args = _check_score(_build_example(tmp_path, monkeypatch, cfg), body, expected)
    if primary == "structured_match":
        assert args["local_fields"] == {key: body["draft_output"][key] for key in "abcd"}
        assert args["remote_fields"] == {key: body["final_output"][key] for key in "abcd"}
    else:
        assert "local_fields" not in args and "remote_fields" not in args


@pytest.mark.parametrize("strict", [False, True])
def test_ordinary_comparisons_retain_secondary_fields(tmp_path, monkeypatch, strict):
    cfg = _shape_config(strict, secondary="structured_match")
    engine = _build_example(tmp_path, monkeypatch, cfg)._confidence_engine
    draft = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}
    final = {**draft, "e": 6}
    result = engine.record_comparison("shape", "{}", json.dumps(draft), json.dumps(final), draft, final)
    assert result.score == 0.8


@pytest.mark.parametrize("category,priority,expected", [("billing", 1, 0.0), ("technical", 2, 1.0)])
def test_factory_scoring_example(tmp_path, monkeypatch, category, priority, expected):
    """The shipped example still scores by exact output equality."""
    cfg = _example_config()
    assert cfg["strict_structured_match"] is False
    body = {
        "skill": "classify_ticket",
        "input": {"text": "test"},
        "draft_output": {"category": category, "priority": priority},
        "final_output": {"category": "technical", "priority": 2},
    }
    _check_score(_build_example(tmp_path, monkeypatch, cfg), body, expected)


@pytest.mark.parametrize("source", ["factory", "injected", "params"])
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("case", ["wrong", "nested", "missing", "draft_missing", "final_missing", "exact", "feedback"])
def test_injected_structured_scoring(tmp_path, monkeypatch, source, strict, case):
    apprentice = _build_example(tmp_path, monkeypatch, _shape_config(strict))
    engine = apprentice._confidence_engine
    if source == "params":
        params = {"match_fields": list("abcd"), "strict_structured_match": strict}
        task = {"evaluator_type": "structured_match", "params": params}
        config = engine._config.model_copy(update={"task_evaluator_configs": {"shape": task}})
        engine = ConfidenceEngine(config, {"structured_match": StructuredMatchEvaluator()})
    if source != "factory":
        apprentice = Apprentice(
            apprentice._config,
            config_loader=apprentice._config_loader,
            confidence_engine=engine,
            training_data_store=apprentice._training_data_store,
        )
    if case == "feedback":
        body = {"request_id": "req-1", "skill": "shape", "feedback_type": "accept"}
        _check_score(apprentice, body, 1.0, "/v1/feedback")
        return

    draft = {"a": 1, "b": 2, "c": 3, "d": 4}
    final = {**draft, "d": 5 if case == "wrong" else 4}
    if case == "nested":
        draft["d"], final["d"] = [{"value": True}], [{"value": 1}]
    if case in ("missing", "draft_missing"):
        del draft["d"]
    if case in ("missing", "final_missing"):
        del final["d"]
    body = {"skill": "shape", "draft_output": draft, "final_output": final}
    _check_score(apprentice, body, 0.75 if strict and case != "exact" else 1.0)


@pytest.mark.parametrize(
    ("strict", "case", "expected"),
    [
        (True, "ordinary", 0.75),
        (False, "ordinary", 1.0),
        (None, "ordinary", 1.0),
        (True, "ignored", 0.75),
        (True, "unused_output", 0.75),
        (True, "unused_nonzero", 0.75),
        (True, "secondary_decimal", 0.75),
        (True, "invalid_field", None),
        (True, "decimal", 0.75),
        (True, "tiny", 0.75),
        (True, "secondary", 1.0),
        (True, "exact_first", 0.0),
        (True, "semantic_similarity", 1.0),
    ],
)
def test_factory_scoring(tmp_path, monkeypatch, strict, case, expected):
    secondary = {"secondary": "exact_match", "secondary_decimal": "structured_match"}.get(case)
    cfg = _shape_config(strict, secondary=secondary)
    evaluators = cfg["tasks"][0]["evaluators"]
    if case == "exact_first":
        evaluators.insert(0, {"type": "exact_match", "match_fields": [{"name": "e"}]})
    if case == "semantic_similarity":
        evaluators[0].update(type=case, semantic_model="fake")
    apprentice = _build_example(tmp_path, monkeypatch, cfg)
    body = '{"skill":"shape","draft_output":{"a":1,"b":2,"c":3,"d":4},"final_output":{"a":1,"b":2,"c":3,"d":5}}'
    if case == "ignored":
        body = body[:-1] + ',"extra":0e99999999999999999999}'
    elif case == "secondary_decimal":
        body = body[:-2] + ',"e":1e99999999999999999999}}'
    elif case in ("unused_output", "unused_nonzero"):
        number = "0e99999999999999999999" if case == "unused_output" else "1e99999999999999999999"
        body = body[:-2] + ',"extra":' + number + "}}"
    elif case == "invalid_field":
        body = body.replace('"d":5', '"d":[1e99999999999999999999]')
    elif case == "decimal":
        body = body.replace('"d":4', '"d":9007199254740992.0').replace('"d":5', '"d":9007199254740993.0')
    elif case == "tiny":
        body = body.replace('"d":4', '"d":1e-500').replace('"d":5', '"d":2e-500')
    elif case == "secondary":
        body = body.replace('"d":5', '"d":4')
    _check_score(apprentice, body, expected)
