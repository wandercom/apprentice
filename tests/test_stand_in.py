"""The stand-in earns one kind of request at a time, and loses it on one mistake.

The live tests wire everything with the real factory. Only the two HTTP ends,
the local model server and the paid API, are made up.
"""

import asyncio
import json
import random
from pathlib import Path

import httpx
import pytest
import yaml

from apprentice.apprentice_class import BudgetExhaustedError
from apprentice.config_loader import ConfigError
from apprentice.factory import build_from_config
from apprentice.stand_in import ExamCase, StandInGate, StandInRules

TASK = "classify_ticket"
LOCAL = "llama3.1:8b"
COSTLY = "claude-sonnet-4-5-20250929"
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "apprentice.yaml"


def cases(kind, right, wrong=0, unknown=0, start=0):
    results = [True] * right + [False] * wrong + [None] * unknown
    return [ExamCase(f"{kind}-{start + i}", kind, result) for i, result in enumerate(results)]


def gate_at(path, clock=lambda: 0.0, **rules):
    settings = {"mark": 0.9, "kind_field": "category", **rules}
    return StandInGate(StandInRules(**settings), path, COSTLY, random.Random(7), now=clock)


@pytest.fixture
def gate(tmp_path):
    return gate_at(tmp_path / "record.jsonl")


# -- earning a kind -----------------------------------------------------------


def test_each_kind_is_earned_apart_from_the_others(gate):
    report = gate.exam(TASK, "v1", cases("billing", 60) + cases("account", 50, wrong=10), "people")

    assert gate.works(TASK, "billing", "v1")
    assert not gate.works(TASK, "account", "v1")
    assert not gate.works(TASK, "never-seen", "v1")
    assert report["account"].mistakes == tuple(f"account-{i}" for i in range(50, 60))


def test_a_new_version_starts_with_nothing(gate):
    gate.exam(TASK, "v1", cases("billing", 60), "people")
    assert not gate.works(TASK, "billing", "v2")


def test_a_few_right_answers_are_not_enough(gate):
    gate.exam(TASK, "v1", cases("billing", 10), "people")
    assert not gate.works(TASK, "billing", "v1")


def test_a_case_nobody_could_settle_proves_nothing(gate):
    report = gate.exam(TASK, "v1", cases("billing", 10, unknown=90), "people")
    assert (report["billing"].total, report["billing"].unknown) == (10, 90)
    assert not gate.works(TASK, "billing", "v1")


def test_the_same_case_never_counts_twice(gate):
    gate.exam(TASK, "v1", cases("billing", 20), "people")
    with pytest.raises(ValueError, match="already counted"):
        gate.exam(TASK, "v1", cases("billing", 20), "people")
    with pytest.raises(ValueError, match="already counted"):
        gate.exam(TASK, "v1", cases("account", 1) * 60, "people")


def test_every_try_makes_the_next_one_harder(gate):
    # 40 of 40 passes a first try, but not a tenth one.
    for version in range(9):
        gate.exam(TASK, f"bad{version}", cases("billing", 1), "people")
    gate.exam(TASK, "v1", cases("billing", 40) + cases("account", 40), "people")
    assert gate.works(TASK, "account", "v1")
    assert not gate.works(TASK, "billing", "v1")


@pytest.mark.parametrize("settler", ["v1", COSTLY, " "])
def test_neither_model_can_settle_a_case(gate, settler):
    with pytest.raises(ValueError, match="somebody other"):
        gate.exam(TASK, "v1", cases("billing", 60), settler)


# -- losing it ----------------------------------------------------------------


def test_one_settled_mistake_takes_back_that_kind_only(gate):
    gate.exam(TASK, "v1", cases("billing", 60) + cases("account", 60), "people")
    gate.answered("r1", TASK, "billing", "v1")

    standing = gate.settle("r1", False, "the customer")

    assert (standing.state, standing.mistakes) == ("withdrawn", ("r1",))
    assert not gate.works(TASK, "billing", "v1")
    assert gate.works(TASK, "account", "v1")


def test_a_mistake_stays_a_mistake_when_settled_again(gate):
    gate.exam(TASK, "v1", cases("billing", 60), "people")
    gate.answered("r1", TASK, "billing", "v1")
    gate.settle("r1", False, "the customer")
    assert gate.settle("r1", True, "somebody else").mistakes == ("r1",)
    assert not gate.works(TASK, "billing", "v1")


def test_differences_nobody_settles_pause_the_kind_until_they_are_settled(tmp_path):
    gate = gate_at(tmp_path / "record.jsonl", max_waiting=2)
    gate.exam(TASK, "v1", cases("billing", 60), "people")
    mine, costly = '{"category": "billing"}', '{"category": "account"}'
    assert not gate.compare("r1", TASK, "v1", mine, costly)
    assert gate.works(TASK, "billing", "v1")
    gate.compare("r2", TASK, "v1", mine, costly)
    assert not gate.works(TASK, "billing", "v1")
    gate.settle("r1", True, "people")
    assert gate.works(TASK, "billing", "v1")


def test_proof_goes_out_of_date(tmp_path):
    now = [0.0]
    gate = gate_at(tmp_path / "record.jsonl", clock=lambda: now[0], good_for_days=30)
    gate.exam(TASK, "v1", cases("billing", 60), "people")
    now[0] = 31 * 86_400
    assert not gate.works(TASK, "billing", "v1")
    assert not gate.any_working(TASK)


def test_a_new_path_in_front_makes_every_kind_prove_itself_again(tmp_path):
    path = tmp_path / "record.jsonl"
    gate_at(path).exam(TASK, "v1", cases("billing", 60), "people")
    assert gate_at(path).works(TASK, "billing", "v1")
    assert not gate_at(path, in_front="word rules 1").works(TASK, "billing", "v1")


# -- the record ---------------------------------------------------------------


def test_a_restart_keeps_what_was_earned_and_what_was_lost(tmp_path):
    path = tmp_path / "record.jsonl"
    gate = gate_at(path)
    before = gate.exam(TASK, "v1", cases("billing", 60) + cases("account", 60), "people")
    before["billing"] = gate.check(TASK, "billing", "v1", "r1", False, "the customer")
    assert gate_at(path).report(TASK, "v1") == before


def test_a_damaged_record_stops_instead_of_guessing(tmp_path):
    path = tmp_path / "record.jsonl"
    gate_at(path).exam(TASK, "v1", cases("billing", 60), "people")
    with path.open("a") as file:
        file.write('{"event": "che')
    with pytest.raises(ValueError, match="line 2"):
        gate_at(path)


def test_a_mistake_counts_even_when_it_cannot_be_saved(gate, monkeypatch):
    gate.exam(TASK, "v1", cases("billing", 60), "people")

    def full(*args, **kwargs):
        raise OSError("no space left")

    monkeypatch.setattr(Path, "open", full)
    with pytest.raises(OSError):
        gate.check(TASK, "billing", "v1", "r1", False, "the customer")
    assert not gate.works(TASK, "billing", "v1")
    with pytest.raises(OSError):
        gate.exam(TASK, "v2", cases("billing", 60), "people")
    assert not gate.works(TASK, "billing", "v2")


def test_some_answers_wait_for_a_person_even_when_both_models_agree(tmp_path):
    gate = gate_at(tmp_path / "record.jsonl", agreed_share=1.0)
    gate.exam(TASK, "v1", cases("billing", 60), "people")
    both = json.dumps({"category": "billing"})

    assert gate.compare("r1", TASK, "v1", both, both)
    assert gate.report(TASK, "v1")["billing"].waiting == ("r1",)

    # They were wrong together, and only a person can say so.
    assert gate.settle("r1", False, "people").state == "withdrawn"


def test_a_long_clean_record_does_not_excuse_a_new_mistake(gate):
    gate.exam(TASK, "v1", cases("billing", 1_000), "people")
    assert gate.check(TASK, "billing", "v1", "live-1", False, "people").state == "withdrawn"


# -- live, through the real factory -------------------------------------------


class World:
    """A made-up model server and a made-up paid API."""

    def __init__(self, local, costly):
        self.local, self.costly = local, costly
        self.local_calls = self.paid_calls = 0

    def ollama(self, request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": LOCAL}]})
        self.local_calls += 1
        body = {"response": self.local, "model": LOCAL, "eval_count": 1, "prompt_eval_count": 1}
        return httpx.Response(200, json=body)

    def paid(self, request):
        self.paid_calls += 1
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
        config["stand_in"] = {"mark": 0.9, "kind_field": "category", "check_share": check_share}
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


def answer(category):
    return json.dumps({"category": category, "priority": "3"})


def ask(app, times=1):
    async def go():
        async with app:
            return [await app.run(TASK, {"text": f"message {i}"}) for i in range(times)]
    return asyncio.run(go())


def test_live_an_earned_kind_is_answered_without_paying(tmp_path, monkeypatch):
    world = World(answer("billing"), answer("billing"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, stand_in=True))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60), "people")

    results = ask(app, 40)

    assert {result.source.value for result in results} == {"local"}
    assert world.paid_calls < 5


@pytest.mark.parametrize("exam", [[], cases("account", 60)], ids=["never examined", "another kind"])
def test_live_an_unearned_kind_goes_to_the_costly_model(tmp_path, monkeypatch, exam):
    world = World(answer("billing"), answer("technical"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, stand_in=True))
    if exam:
        app.stand_in.exam(TASK, LOCAL, exam, "people")

    results = ask(app, 20)

    assert {result.source.value for result in results} == {"remote"}
    assert all("technical" in result.output["content"] for result in results)
    assert world.paid_calls == 20


def test_live_one_mistake_sends_the_next_request_back(tmp_path, monkeypatch):
    world = World(answer("billing"), answer("billing"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, stand_in=True))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60), "people")
    [first] = ask(app)
    assert first.source.value == "local"

    app.stand_in.settle(first.request_id, False, "the customer")

    assert ask(app)[0].source.value == "remote"


def test_live_when_the_two_differ_the_costly_answer_goes_out(tmp_path, monkeypatch):
    world = World(answer("billing"), answer("technical"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, check_share=1.0, stand_in=True))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60), "people")

    [result] = ask(app)

    assert "technical" in result.output["content"]
    assert app.stand_in.report(TASK, LOCAL)["billing"].waiting == (result.request_id,)


@pytest.mark.parametrize("settings", [{}, {"stand_in": True}], ids=["phases", "stand-in"])
def test_live_no_money_never_means_an_unproven_answer(tmp_path, monkeypatch, settings):
    world = World(answer("billing"), answer("billing"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, broke=True, **settings))
    with pytest.raises(BudgetExhaustedError):
        ask(app)
    assert (world.local_calls, world.paid_calls) == (0, 0)


def test_live_no_money_still_leaves_what_was_earned(tmp_path, monkeypatch):
    world = World(answer("billing"), answer("billing"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, broke=True, stand_in=True))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60), "people")
    assert ask(app)[0].source.value == "local"

    world.local = answer("account")
    with pytest.raises(BudgetExhaustedError):
        ask(app)


def test_live_a_failing_costly_model_never_means_an_unproven_answer(tmp_path, monkeypatch):
    world = World(answer("billing"), None)
    app = asyncio.run(build(tmp_path, monkeypatch, world, check_share=1.0, stand_in=True))
    with pytest.raises(Exception, match="remote_unavailable"):
        ask(app)


def test_the_kind_must_be_a_field_the_task_answers_with(tmp_path, monkeypatch):
    config = yaml.safe_load(EXAMPLE.read_text())
    config["stand_in"] = {"kind_field": "categry"}
    monkeypatch.setenv("ANTHROPIC_API_KEY", "made-up")
    path = tmp_path / "apprentice.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError):
        asyncio.run(build_from_config(str(path)))


def test_the_example_configuration_builds_a_gate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    app = asyncio.run(build_from_config(str(EXAMPLE.with_name("stand_in.yaml"))))
    assert app.stand_in.report(TASK, LOCAL) == {}
