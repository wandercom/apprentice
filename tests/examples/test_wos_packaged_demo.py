"""Run the integration guide's request bodies through the WOS client offline."""

import asyncio
import io
import json
import re
import runpy
import sys
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest

from apprentice import config_loader, middleware, package_runtime
from apprentice.cli.serve import ApprenticeServer
from apprentice.pii_tokenizer import PIITokenizer, TokenRegistry
from apprentice.skill_package import load_skill_package, read_path
from apprentice.training_data_store import TrainingDataStore, TrainingDataStoreConfig
from examples.wos_client import _LocalConnection, create_client, main

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
CONTACT, COPY, DEMO = "contact@example.invalid", "copy@example.invalid", "demo@example.invalid"
PHONES = ("+1 (202) 555-0142", 2025550142, "12025550142", "+44 20 7946 0142", 5550142)
CALLBACKS = (
    None, "+1 (202) 555-0142", "(202) 555-0142", "202 555 0142", "202-555-0142", "202‑555‑0142", "+44 (0)20 7946 0142",
    "+1 (202) 555-0142x17", "2025550142X17", "202-555-0142 ext. 17", "12025550142", "+44 20 7946 0142",
)
REPEATED_PHONES = [(p, str(p)) for p in ("202‑555‑0142", 5550142, "5550142", "555.0142", "+44 (0)20 7946 0142")]
LOCAL_PAIRS = [*product((5550142, 5550142.0, "555 0142"), ("555-0142", "555.0142")), ("555-0142", "5550142"),
               ("555.0142", "555‑0142"), ("5550142", "555 - 0142"), ("5550142x17", "555-0142 ext. 17")]


def documented_config(directory):
    guide = (EXAMPLES.parent / "docs/wos-integration.md").read_text(encoding="utf-8")
    section = guide.partition("## Run the packaged ticket example\n")[2].partition("\n## ")[0]
    sample = re.search(r"```json\n(.*?)\n```", section, re.DOTALL)
    assert sample, "Missing JSON configuration in the WOS integration guide"
    path = directory / "wos-demo.json"
    assert f"python examples/wos_client.py --config {path.name}" in section
    path.write_text(sample.group(1), encoding="utf-8")
    return path, json.loads(sample.group(1))


def offline_client(respond, **options):
    return httpx.AsyncClient(base_url="http://example.test", transport=httpx.MockTransport(respond), **options)


@pytest.mark.parametrize("configured, injected", [(False, False), (False, True), (True, True)])
def test_recommendation_timeout_stops_before_feedback(tmp_path, monkeypatch, configured, injected):
    path = documented_config(tmp_path)[0] if configured else None
    respond = AsyncMock(side_effect=[httpx.Response(200, json={}), httpx.ReadTimeout("late recommendation")])
    monkeypatch.setattr("examples.wos_client.create_client", lambda **kwargs: offline_client(respond))
    factory = (lambda: offline_client(respond, timeout=0.25)) if injected else None
    with pytest.raises(httpx.ReadTimeout):
        asyncio.run(main(client_factory=factory, config_path=path))
    event, recommendation = (call.args[0] for call in respond.await_args_list)
    assert (event.url.path, recommendation.url.path) == ("/v1/events", "/v1/recommendations")
    assert recommendation.extensions["timeout"] == httpx.Timeout(0.25 if injected else 5.0).as_dict()


async def handle_request(server, request):
    """Give the real server exactly what the local client writes to the socket."""
    connection = _LocalConnection(request.url.host, request.url.port)
    connection.sock = Mock()
    connection.send_request(request)
    connection.sock.sendall.assert_called_once()
    reader = asyncio.StreamReader()
    reader.feed_data(connection.sock.sendall.call_args.args[0])
    reader.feed_eof()
    writer = MagicMock(spec=asyncio.StreamWriter, get_extra_info=Mock(return_value=None))
    await server._handle_connection(reader, writer)
    writer.write.assert_called_once()
    head, content = writer.write.call_args.args[0].split(b"\r\n\r\n", 1)
    return httpx.Response(int(head.split()[1]), content=content)


@pytest.fixture
def offline_app(tmp_path):
    with patch.object(config_loader, "_UNRESOLVED_VARS", []):  # Keep unresolved sample variables local to this load.
        config = config_loader.load_config(EXAMPLES / "apprentice.yaml", env={})
    store = TrainingDataStore()
    store.initialize(TrainingDataStoreConfig(base_dir=str(tmp_path), holdout_percentage=0))
    return SimpleNamespace(
        run=AsyncMock(return_value=SimpleNamespace(output={"category": "technical", "priority": 3})),
        _real_config=config,
        _skill_package=load_skill_package(EXAMPLES / config.skill_package.path),
        _training_data_store=store,
        _middleware_pipeline=middleware.MiddlewarePipeline([PIITokenizer()]),
        _package_runtime_state=package_runtime.PackageRuntimeState(),
        _confidence_engine=Mock(spec=["record_comparison"]),
    )


def test_packaged_demo(tmp_path, offline_app, monkeypatch):
    config_path, demo = documented_config(tmp_path)
    provider, package = offline_app._real_config.provider, offline_app._skill_package
    skill, recommendation_id = demo["recommendation"]["skill"], "offline-recommendation-7"
    server, calls = ApprenticeServer(offline_app), []

    async def respond(request):
        path, body = request.url.path, json.loads(request.content) if request.content else None
        calls.append((request.method, path, body))
        response = await handle_request(server, request)
        assert response.status_code == 200, response.text
        result = response.json()
        if path == "/v1/events":
            mapping = package.mapping_for_event(body["event_type"])
            assert mapping is not None and mapping.skill == skill and mapping.output_path
            ticket, label = read_path(body, mapping.input_path), read_path(body, mapping.output_path)
            assert isinstance(ticket, dict) and isinstance(label, dict)
            assert isinstance(ticket["text"], str) and ticket["text"].strip()
            assert label["category"] and label["priority"]
            (example,) = offline_app._training_data_store.iter_training_examples(skill)
            assert result["mapped"] is True and example.task_type == mapping.skill
            assert (json.loads(example.input), json.loads(example.output)) == (ticket, label)
        elif path == "/v1/recommendations":
            assert body["skill"] in {task.task_name for task in offline_app._real_config.tasks}
            assert isinstance(body["context"]["text"], str) and body["context"]["text"].strip()
            assert request.extensions["timeout"]["read"] > provider.timeout_seconds * (provider.max_retries + 1)
            assert body.get("request_id") != recommendation_id
            assert (result["recommendation_id"], result["skill_name"]) == (recommendation_id, skill)
        elif path == "/v1/feedback":
            assert result == {"status": "recorded", "match_score": 1.0}
        elif path == "/v1/skills":
            assert skill in {item["name"] for item in result["skills"]}
        return response

    monkeypatch.setattr("apprentice.wos_handler.uuid", SimpleNamespace(uuid4=lambda: recommendation_id))
    monkeypatch.setattr("examples.wos_client.create_client", lambda **kwargs: offline_client(respond))
    assert asyncio.run(main(config_path=config_path)) == 0
    feedback = {"request_id": recommendation_id, "skill": skill, "feedback_type": "accept"}
    assert calls == [
        ("POST", "/v1/events", demo["event"]), ("POST", "/v1/recommendations", demo["recommendation"]),
        ("POST", "/v1/feedback", feedback), ("GET", "/v1/skills", None),
    ]
    offline_app.run.assert_awaited_once_with(skill, demo["recommendation"]["context"])
    (decision,) = offline_app._package_runtime_state.all_statuses()
    assert (decision.task_name, decision.decisions, decision.confidence) == (skill, 1, 1.0)
    offline_app._confidence_engine.record_comparison.assert_called_once_with(
        task_id=skill, input_data=f"feedback:{recommendation_id}", local_output="{}", remote_output="score:1.0"
    )


class TestClientConfig(unittest.TestCase):
    def run_cli(self, *args, module=None):
        module = module or MagicMock(AsyncBaseTransport=object)
        client = module.AsyncClient.return_value.__aenter__.return_value
        ok = httpx.Response(200, json={})
        client.post.side_effect = [ok, httpx.Response(200, json={"recommendation_id": "choice-5"}), ok]
        client.get.return_value = httpx.Response(200, json=[])
        argv = [str(EXAMPLES / "wos_client.py"), *args]
        with patch.dict(sys.modules, {"httpx": module}), patch.object(sys, "argv", argv):
            sys.modules.pop("examples.wos_client", None)
            runpy.run_module("examples.wos_client", run_name="__main__")
        self.assertNotIn("timeout", module.AsyncClient.call_args.kwargs)
        self.assertEqual(module.AsyncClient.call_args.kwargs.get("transport") is not None, bool(args))
        posts = client.post.await_args_list
        self.assertEqual([call.args[0] for call in posts], ["/v1/events", "/v1/recommendations", "/v1/feedback"])
        self.assertEqual(posts[1].kwargs.get("timeout", "default"), (5, 180, 5, 5) if args else "default")
        client.get.assert_awaited_once_with("/v1/skills")
        event, request, feedback = (call.kwargs["json"] for call in posts)
        self.assertEqual(feedback, {"skill": request["skill"], "request_id": "choice-5", "feedback_type": "accept"})
        return event, request

    def test_no_options_keep_the_chat_demo(self):
        event, request = self.run_cli()
        self.assertEqual((event["event_type"], request["skill"]), ("message_received", "guest_response"))
        self.assertEqual(request["context"]["recent_messages"][-1]["text"], event["payload"]["text"])

    def test_cli_uses_the_documented_config(self):
        path, demo = documented_config(Path(self.enterContext(TemporaryDirectory())))
        self.assertEqual(self.run_cli("--config", str(path)), (demo["event"], demo["recommendation"]))

    def test_cli_forwards_other_request_bodies(self):
        event = {"event_type": "color.selected", "payload": {"color": "blue"}}
        request = {"skill": "name_color", "context": {"rgb": [0, 0, 255]}, "request_id": "input-3"}
        path = Path(self.enterContext(TemporaryDirectory())) / "requests.json"
        path.write_text(json.dumps({"event": event, "recommendation": request}), encoding="utf-8")
        self.assertEqual(self.run_cli("--config", str(path)), (event, request))

    def test_cli_tokenizes_event_and_context_before_sending(self):
        path, demo = documented_config(Path(self.enterContext(TemporaryDirectory())))
        ticket = {"text": CONTACT, "metadata": {"recipients": {CONTACT: "cc"}}}
        demo["event"]["payload"]["input"] = demo["recommendation"]["context"] = ticket
        path.write_text(json.dumps(demo), encoding="utf-8")
        event, request = self.run_cli("--config", str(path))
        self.assertEqual(path.read_text(encoding="utf-8"), json.dumps(demo))
        token = event["payload"]["input"]["text"]
        self.assertRegex(token, r"^<PII:email:[0-9a-f]+>$")
        self.assertEqual(event["payload"]["input"]["metadata"]["recipients"], {token: "cc"})
        self.assertEqual(request["context"], event["payload"]["input"])

    def test_unknown_arguments_send_no_requests(self):
        for args in (["--confg", "requests.json"], ["--conf", "requests.json"], ["unexpected"]):
            with self.subTest(args=args):
                module = MagicMock()
                with patch("sys.stderr", new_callable=io.StringIO) as errors, self.assertRaises(SystemExit) as raised:
                    self.run_cli(*args, module=module)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(args[0], errors.getvalue())
                module.AsyncClient.assert_not_called()

    def test_local_transport_writes_headers_and_json_together(self):
        payload = '{"skill":"demo","context":{"text":"Café"}}'.encode("utf-8")
        request = SimpleNamespace(
            method="POST", url=httpx.URL("http://localhost:8710/v1/recommendations"), content=payload,
            headers={"Content-Type": "application/json"}, extensions={"timeout": {"connect": 5.0, "read": 180.0}},
        )
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(b"HTTP/1.1 503 Busy\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy")
        with patch("httpx.AsyncClient") as factory, patch("socket.create_connection", return_value=sock):
            create_client(local_demo=True)
            response = asyncio.run(factory.call_args.kwargs["transport"].handle_async_request(request))
        sock.sendall.assert_called_once()
        headers, body = sock.sendall.call_args.args[0].split(b"\r\n\r\n", 1)
        self.assertTrue(headers.startswith(b"POST /v1/recommendations HTTP/1.1\r\n"))
        self.assertIn(f"Content-Length: {len(payload)}".encode(), headers)
        self.assertEqual(body, payload)
        sock.settimeout.assert_called_once_with(180.0)
        self.assertEqual((response.status_code, response.content), (503, b"busy"))
        sock.close.assert_called_once()

    def test_invalid_config_sends_no_requests(self):
        factory = Mock()
        path, demo = documented_config(Path(self.enterContext(TemporaryDirectory())))
        recipients = {CONTACT: "cc", TokenRegistry().tokenize(CONTACT, "email"): "to"}
        demo["event"]["payload"]["input"]["metadata"] = {"recipients": recipients}
        for contents in (
            "{", "[]", "{}", json.dumps(demo),
            '{"event":{"event_type":"sample"},"recommendation":{"context":{}}}',
            '{"event":{"event_type":"sample"},"recommendation":{"skill":"color","context":[]}}',
            '{"event":{"event_type":"sample"},"recommendation":{"skill":"color","context":{"x":1e400}}}',
            r'{"event":{"event_type":"sample"},"recommendation":{"skill":"color","context":{"x":"\ud800"}}}',
            '{"event":{"event_type":"sample","payload":[NaN]},"recommendation":{"skill":"color","context":{}}}',
            r'{"event":{"event_type":"sample","payload":"\udfff"},"recommendation":{"skill":"color","context":{}}}',
        ):
            with self.subTest(contents=contents):
                messages = []
                path.write_text(contents, encoding="utf-8")
                self.assertEqual(asyncio.run(main(messages.append, factory, config_path=path)), 1)
                self.assertIn("Invalid config", messages[-1])
        factory.assert_not_called()


def submit_ticket(tmp_path, app, ticket):
    path, demo = documented_config(tmp_path)
    demo["event"]["payload"]["input"] = demo["recommendation"]["context"] = ticket
    path.write_text(json.dumps(demo, ensure_ascii=False), encoding="utf-8")
    server = ApprenticeServer(app)
    client = offline_client(lambda request: handle_request(server, request))
    assert asyncio.run(main(client_factory=lambda: client, config_path=path)) == 0
    skill = demo["recommendation"]["skill"]
    (example,) = app._training_data_store.iter_training_examples(skill)
    stored = json.loads(example.input)
    app.run.assert_awaited_once_with(skill, stored)
    return example.input, stored


@pytest.mark.parametrize("ticket", [
    *({"text": f"导出失败{s}{DEMO} CC: {COPY}{s}{DEMO}"} for s in (",", "，", "、", "/", "،", "；", "|")),
    {"text": f"mailto:{DEMO}?cc={COPY}"}, {"text": f"mailto:{DEMO}?cc={COPY}&bcc={DEMO}"},
    *({"text": f"Invoice #7654321{end}2026 renewal failed."} for end in ("\n", "\r", "\r\n", "\u2028", "\u2029")),
    *({"metadata": {key: 5550142}, "text": text} for key, text in product(
        ("phone\u2010number", "phone\u2011number"), ("Call 555-0142.", "Call 555-0142\n#7654321"))),
], ids=str)
def test_ticket_text_boundaries(tmp_path, offline_app, ticket):
    _, stored = submit_ticket(tmp_path, offline_app, ticket)
    token = TokenRegistry().tokenize
    text = ticket["text"].replace(COPY, token(COPY, "email")).replace(DEMO, token(DEMO, "email"))
    assert stored["text"] == text.replace("555-0142", token("555-0142", "phone"))
    assert stored.get("metadata", {}) == dict.fromkeys(ticket.get("metadata", {}), token("5550142", "sensitive_field"))


@pytest.mark.parametrize("phone,callback", [*product(PHONES, CALLBACKS), *REPEATED_PHONES, *LOCAL_PAIRS])
@pytest.mark.parametrize("message", [" Please call {}.", "请回电{}。", "{}可以吗？", "请回电{}谢谢。"])
def test_synthetic_contact_storage(tmp_path, offline_app, phone, callback, message):
    recipients = (COPY, "回信@demo.invalid", "copy@demo.email", "copy@demo.name", "回信+tag@demo.name", "नमूना+tag@demo.name")
    fields = {name: f"synthetic-{name}" for name in offline_app._real_config.pii.sensitive_fields}
    phone_keys = ("phone", "contact.phone", "Phone", "contact.PHONE", "phone_number", "mobile", "telephone")
    fields.update(dict.fromkeys((*phone_keys, "phone-number", "Phone Number"), phone), secret="synthetic-secret")
    contact = {"PhOnE": phone, "phoneNumber": phone, "attempts": 2, "reference": "7654321"}
    metadata = {**fields, "recipients": dict.fromkeys(recipients, "cc"), "contact": contact}
    suffix = message.format(callback) if callback else ""
    ticket = {"metadata": metadata, "text": f"How do I change the sign-in address {DEMO}?{suffix}"}
    raw, stored = submit_ticket(tmp_path, offline_app, ticket)
    assert all(str(value) not in raw for value in (DEMO, phone, callback) if value is not None)
    meta = stored["metadata"]
    assert meta.keys() == metadata.keys()
    assert meta["contact"] == {**contact, "PhOnE": meta["phone"], "phoneNumber": meta["phone"]}
    assert meta["recipients"] == {TokenRegistry().tokenize(key, "email"): "cc" for key in recipients}
    assert all(re.fullmatch(r"<PII:sensitive_field:[0-9a-f]+>", meta[name]) for name in fields)
    if callback:
        token = meta["phone"] if callback == str(phone) else TokenRegistry().tokenize(callback, "phone")
        assert stored["text"].endswith(message.format(token))
