"""Run the integration guide's request bodies through the WOS client offline."""

import asyncio
import json
import re
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

from examples.wos_client import main

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"


async def test_packaged_demo(tmp_path):
    import httpx
    import yaml

    from apprentice.cli.serve import ApprenticeServer
    from apprentice.skill_package import load_skill_package, read_path

    guide = (ROOT / "docs/wos-integration.md").read_text(encoding="utf-8")
    section = guide.partition("## Run the packaged ticket example\n")[2].partition("\n## ")[0]
    sample = re.search(r"```json\n(.*?)\n```", section, re.DOTALL)
    assert sample, "Missing JSON configuration in the WOS integration guide"
    config_path = tmp_path / "wos-demo.json"
    config_path.write_text(sample.group(1), encoding="utf-8")
    demo = json.loads(sample.group(1))

    config = yaml.safe_load((EXAMPLES / "apprentice.yaml").read_text(encoding="utf-8"))
    package = load_skill_package(EXAMPLES / config["skill_package"]["path"])
    tasks = {task["task_name"] for task in config["tasks"]}
    store = Mock()
    server = ApprenticeServer(Mock(_training_data_store=store))
    recommendation_id = "offline-recommendation-7"
    calls = []

    async def respond(request):
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        calls.append((request.method, path, body))
        if path == "/v1/events":
            mapping = package.mapping_for_event(body["event_type"])
            assert mapping is not None
            assert mapping.skill == demo["recommendation"]["skill"]
            assert mapping.output_path
            ticket = read_path(body, mapping.input_path)
            label = read_path(body, mapping.output_path)
            assert isinstance(ticket, dict) and isinstance(label, dict)
            assert isinstance(ticket["text"], str) and ticket["text"].strip()
            assert label["category"] and label["priority"]

            result = await server._handle_packaged_event(body, package)
            assert result["mapped"] is True
            store.add_example.assert_called_once()
            example = store.add_example.call_args.args[0]
            assert example.task_type == mapping.skill
            assert json.loads(example.input) == ticket
            assert json.loads(example.output) == label
            return httpx.Response(200, json=result)
        if path == "/v1/recommendations":
            assert body["skill"] in tasks
            text = body["context"]["text"]
            assert isinstance(text, str) and text.strip()
            assert body["request_id"] != recommendation_id
            return httpx.Response(200, json={
                "recommendation_id": recommendation_id,
                "output": {"category": "technical", "priority": 3},
            })
        if path == "/v1/feedback":
            return httpx.Response(200, json={"status": "recorded", "match_score": 1.0})
        if path == "/v1/skills":
            return httpx.Response(200, json={"skills": [{"name": name} for name in tasks]})
        raise AssertionError(f"Unexpected request to {path}")

    def client_factory():
        return httpx.AsyncClient(base_url="http://example.test", transport=httpx.MockTransport(respond))

    assert await main(client_factory=client_factory, config_path=config_path) == 0
    assert calls == [
        ("POST", "/v1/events", demo["event"]),
        ("POST", "/v1/recommendations", demo["recommendation"]),
        ("POST", "/v1/feedback", {
            "request_id": recommendation_id,
            "skill": demo["recommendation"]["skill"],
            "feedback_type": "accept",
        }),
        ("GET", "/v1/skills", None),
    ]


class TestClientConfig(unittest.TestCase):
    def run_cli(self, *args):
        httpx = MagicMock()
        client = httpx.AsyncClient.return_value.__aenter__.return_value
        client.post.side_effect = [
            Mock(status_code=200, json=lambda: {}),
            Mock(status_code=200, json=lambda: {"recommendation_id": "choice-5"}),
            Mock(status_code=200, json=lambda: {}),
        ]
        client.get.return_value = Mock(status_code=200, json=lambda: [])

        script = str(EXAMPLES / "wos_client.py")
        with patch.dict("sys.modules", {"httpx": httpx}), patch("sys.argv", [script, *args]):
            runpy.run_path(script, run_name="__main__")
        client.get.assert_awaited_once_with("/v1/skills")
        return [call.kwargs["json"] for call in client.post.await_args_list]

    def test_no_options_keep_the_chat_demo(self):
        event, request, feedback = self.run_cli()
        self.assertEqual(event["event_type"], "message_received")
        self.assertEqual(request["skill"], "guest_response")
        self.assertEqual(request["context"]["recent_messages"][-1]["text"], event["payload"]["text"])
        self.assertEqual(feedback["skill"], request["skill"])

    def test_cli_forwards_other_request_bodies(self):
        event = {"event_type": "color.selected", "payload": {"color": "blue"}}
        request = {"skill": "name_color", "context": {"rgb": [0, 0, 255]}}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "requests.json"
            path.write_text(json.dumps({"event": event, "recommendation": request}), encoding="utf-8")
            bodies = self.run_cli("--config", str(path))

        self.assertEqual(bodies, [
            event,
            request,
            {"request_id": "choice-5", "skill": "name_color", "feedback_type": "accept"},
        ])

    def test_invalid_config_sends_no_requests(self):
        factory = Mock()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            for contents in (
                "{",
                "[]",
                "{}",
                '{"event":{"event_type":"sample"},"recommendation":{"context":{}}}',
                '{"event":{"event_type":"sample"},"recommendation":{"skill":"color","context":[]}}',
            ):
                with self.subTest(contents=contents):
                    messages = []
                    path.write_text(contents, encoding="utf-8")
                    result = asyncio.run(main(messages.append, factory, config_path=path))
                    self.assertEqual(result, 1)
                    self.assertIn("Invalid config", messages[-1])
        factory.assert_not_called()
