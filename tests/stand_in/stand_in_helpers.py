"""What the stand-in tests share: settled cases, a gate, and a made-up world.

The live tests wire everything with the real factory. Only the two HTTP ends,
the local model server and the paid API, are made up.
"""

import asyncio
import json
import random
from pathlib import Path

import httpx
import yaml

from apprentice.factory import build_from_config
from apprentice.stand_in import ExamCase, StandInGate, StandInRules

TASK = "classify_ticket"
LOCAL = "llama3.1:8b"
COSTLY = "claude-sonnet-4-5-20250929"
EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "apprentice.yaml"


def answer(category):
    return json.dumps({"category": category, "priority": "3"})


def cases(kind, right, wrong=0, unknown=0, start=0, request={}):
    results = [True] * right + [False] * wrong + [None] * unknown
    return [ExamCase(f"{kind}-{start + i}", answer(kind), result, request) for i, result in enumerate(results)]


def gate_at(path, clock=lambda: 0.0, tasks=None, **rules):
    settings = {"mark": 0.9, "kind_field": "category", **rules}
    return StandInGate(StandInRules(**settings), path, COSTLY, random.Random(7), now=clock, tasks=tasks)


def compare(gate, request_id, mine, costly):
    gate.answered(request_id, TASK, gate.kind_of(TASK, mine, {}), "v1")
    return gate.compare(request_id, "a message", mine, costly)


class World:
    """A made-up model server and a made-up paid API."""

    def __init__(self, local, costly):
        self.local, self.costly = local, costly
        self.local_calls = self.paid_calls = 0
        self.while_paying = lambda: None

    def ollama(self, request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": LOCAL}]})
        self.local_calls += 1
        body = {"response": self.local, "model": LOCAL, "eval_count": 1, "prompt_eval_count": 1}
        return httpx.Response(200, json=body)

    def paid(self, request):
        self.paid_calls += 1
        self.while_paying()
        if self.costly is None:
            return httpx.Response(400, json={"error": {"type": "invalid_request_error", "message": "no"}})
        return httpx.Response(200, json={
            "id": "m", "model": COSTLY, "stop_reason": "end_turn",
            "content": [{"type": "text", "text": self.costly}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        })


async def build(tmp_path, monkeypatch, world, broke=False, check_share=0.01, **settings):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "made-up")
    config = yaml.safe_load(EXAMPLE.read_text())
    del config["skill_package"]
    config.update(settings)
    if "stand_in" in config:
        config["stand_in"] = {"mark": 0.9, "kind_field": "category", "check_share": check_share, **settings["stand_in"]}
    if broke:
        config["budget"]["max_daily_cost_usd"] = 0.01  # Less than one request costs.
        config["budget"]["on_exhausted"] = "stop"
    path = tmp_path / "apprentice.yaml"
    path.write_text(yaml.safe_dump(config))
    app = await build_from_config(str(path))
    app._local_client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(world.ollama), base_url="http://local")
    app._remote_client._http_client = httpx.AsyncClient(transport=httpx.MockTransport(world.paid))
    if app.stand_in is not None:
        app.stand_in._rng = random.Random(7)
    return app


def ask(app, times=1):
    async def go():
        async with app:
            return [await app.run(TASK, {"text": f"message {i}"}) for i in range(times)]
    return asyncio.run(go())
