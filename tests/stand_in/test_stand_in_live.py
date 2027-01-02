"""An answer from an unearned kind never goes out, whatever breaks on the way."""

import asyncio

import pytest
import yaml
from stand_in_helpers import EXAMPLE, LOCAL, TASK, World, answer, ask, build, cases

from apprentice.apprentice_class import BudgetExhaustedError
from apprentice.config_loader import ConfigError
from apprentice.factory import build_from_config
from apprentice.stand_in_ledger import Ledger


def test_live_an_earned_kind_is_answered_without_paying(tmp_path, monkeypatch):
    world = World(answer("billing"), answer("billing"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, stand_in={}))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60), "people")

    results = ask(app, 40)

    assert {result.source.value for result in results} == {"local"}
    assert world.paid_calls < 5


@pytest.mark.parametrize("exam", [[], cases("account", 60)], ids=["never examined", "another kind"])
def test_live_an_unearned_kind_goes_to_the_costly_model(tmp_path, monkeypatch, exam):
    world = World(answer("billing"), answer("technical"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, stand_in={}))
    if exam:
        app.stand_in.exam(TASK, LOCAL, exam, "people")

    results = ask(app, 20)

    assert {result.source.value for result in results} == {"remote"}
    assert all("technical" in result.output["content"] for result in results)
    assert world.paid_calls == 20


def test_live_one_mistake_sends_the_next_request_back(tmp_path, monkeypatch):
    world = World(answer("billing"), answer("billing"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, stand_in={}))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60), "people")
    [first] = ask(app)
    assert first.source.value == "local"

    app.stand_in.settle(first.request_id, False, "the customer")

    assert ask(app)[0].source.value == "remote"


def test_live_when_the_two_differ_the_costly_answer_goes_out(tmp_path, monkeypatch):
    world = World(answer("billing"), answer("technical"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, check_share=1.0, stand_in={}))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60), "people")

    [result] = ask(app)

    assert "technical" in result.output["content"]
    [(request_id, case)] = app.stand_in.report(TASK, LOCAL)["billing"].waiting.items()
    assert request_id == result.request_id
    assert "message 0" in case.request and "technical" in case.costly


@pytest.mark.parametrize("settings", [{}, {"stand_in": {}}], ids=["phases", "stand-in"])
def test_live_no_money_never_means_an_unproven_answer(tmp_path, monkeypatch, settings):
    world = World(answer("billing"), answer("billing"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, broke=True, **settings))
    with pytest.raises(BudgetExhaustedError):
        ask(app)
    assert (world.local_calls, world.paid_calls) == (0, 0)


@pytest.mark.parametrize("answered_by", ["some-model-20260101", "claude-3-haiku"], ids=["no price", "another price"])
def test_live_paid_calls_use_up_the_money(tmp_path, monkeypatch, answered_by):
    # The name the API answers under never changes what the configuration says a call costs.
    monkeypatch.setattr("stand_in_helpers.COSTLY", answered_by)
    world = World(answer("billing"), answer("billing"))
    budget = {**yaml.safe_load(EXAMPLE.read_text())["budget"], "on_exhausted": "stop", "max_daily_cost_usd": 0.0107}
    app = asyncio.run(build(tmp_path, monkeypatch, world, budget=budget))

    async def ask_until_refused():
        async with app:
            for _ in range(10):
                await app.run(TASK, {"text": "a message"})

    # One request is held at $0.0105 and costs $0.000105, so the third is too many.
    with pytest.raises(BudgetExhaustedError, match="daily") as refused:
        asyncio.run(ask_until_refused())
    assert world.paid_calls == 2
    assert refused.value.budget_limit_usd == pytest.approx(0.0107)
    assert refused.value.budget_used_usd == pytest.approx(0.00021)


def test_live_no_money_still_leaves_what_was_earned(tmp_path, monkeypatch):
    world = World(answer("billing"), answer("billing"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, broke=True, stand_in={}))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60), "people")

    async def earned_then_not():
        async with app:
            earned = await app.run(TASK, {"text": "a message"})
            world.local = answer("account")
            with pytest.raises(BudgetExhaustedError):
                await app.run(TASK, {"text": "a message"})
            return earned.source.value, world.local_calls

    assert asyncio.run(earned_then_not()) == ("local", 2)


def test_live_a_failing_costly_model_never_means_an_unproven_answer(tmp_path, monkeypatch):
    world = World(answer("billing"), None)
    app = asyncio.run(build(tmp_path, monkeypatch, world, check_share=1.0, stand_in={}))
    with pytest.raises(Exception, match="remote_unavailable"):
        ask(app)


@pytest.mark.parametrize("rules", [
    {}, {"kind_field": None}, {"kind_field": None, "request_field": "text"},
], ids=["kind from the answer", "one kind", "kind from the request"])
def test_live_an_answer_that_misses_a_field_goes_to_the_costly_model(tmp_path, monkeypatch, rules):
    world = World(answer("billing"), answer("billing"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, stand_in=rules))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60, request={"text": "message 0"}), "people")

    async def whole_then_partial():
        async with app:
            whole = await app.run(TASK, {"text": "message 0"})
            world.local = '{"category": "billing"}'
            return whole.source.value, (await app.run(TASK, {"text": "message 0"})).source.value

    assert asyncio.run(whole_then_partial()) == ("local", "remote")


def lose_it(app):
    app.stand_in.check(TASK, "billing", LOCAL, "earlier", False, "the customer")


@pytest.mark.parametrize("costly", [answer("billing"), None], ids=["costly answers", "costly fails"])
def test_live_a_mistake_settled_while_a_model_answers_counts(tmp_path, monkeypatch, costly):
    world = World(answer("billing"), costly)
    app = asyncio.run(build(tmp_path, monkeypatch, world, check_share=1.0, stand_in={}))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60), "people")
    world.while_paying = lambda: lose_it(app)
    if costly is None:
        with pytest.raises(Exception, match="stand_in_withdrawn"):
            ask(app)
    else:
        assert ask(app)[0].source.value == "remote"


@pytest.mark.parametrize("check_share", [0.01, 1.0], ids=["cheap alone", "both answered"])
def test_live_a_mistake_settled_just_before_the_answer_leaves_counts(tmp_path, monkeypatch, check_share):
    world = World(answer("billing"), answer("billing"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, check_share=check_share, stand_in={}))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60), "people")
    record_spend = app._router.budget_manager.record_spend

    async def spend_and_lose_it(cost):
        await record_spend(cost)
        lose_it(app)

    monkeypatch.setattr(app._router.budget_manager, "record_spend", spend_and_lose_it)
    if check_share == 1.0:
        assert ask(app)[0].source.value == "remote"
    else:
        with pytest.raises(Exception, match="stand_in_withdrawn"):
            ask(app)


@pytest.mark.parametrize("broke", [True, False], ids=["no money", "costly model down"])
def test_live_checks_that_cannot_be_made_pause_the_kind(tmp_path, monkeypatch, broke):
    world = World(answer("billing"), None)
    app = asyncio.run(build(tmp_path, monkeypatch, world, broke=broke, check_share=1.0, stand_in={}))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60), "people")

    async def ask_until_refused():
        async with app:
            for count in range(10):
                try:
                    assert (await app.run(TASK, {"text": f"message {count}"})).source.value == "local"
                except Exception as error:
                    return count, str(error)

    count, error = asyncio.run(ask_until_refused())
    assert count == 4 and "stand_in" in error
    standing = app.stand_in.report(TASK, LOCAL)["billing"]
    assert (standing.state, len(standing.waiting)) == ("paused", 5)


def test_live_a_full_disk_never_blocks_the_costly_answer(tmp_path, monkeypatch):
    world = World(answer("billing"), answer("technical"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, check_share=1.0, stand_in={}))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60), "people")

    def full(ledger, entry, undo=False):
        raise OSError("no space left")

    monkeypatch.setattr(Ledger, "add", full)
    assert "technical" in ask(app)[0].output["content"]
    assert not app.stand_in.any_working(TASK)


@pytest.mark.parametrize("costly", [None, answer("billing")], ids=["paid model fails", "both answer"])
def test_live_the_audit_tells_a_check_that_was_due_from_one_that_was_made(tmp_path, monkeypatch, costly):
    app = asyncio.run(build(
        tmp_path, monkeypatch, World(answer("billing"), costly), check_share=1.0, stand_in={}))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60), "people")
    logged = []
    monkeypatch.setattr(app._router.audit_logger._logger, "log", logged.append)

    ask(app)

    assert logged[0].details["check_due"] is True
    assert logged[0].details["both_answered"] is (costly is not None)


def test_live_a_check_lost_with_its_mark_shows_until_the_others_know(tmp_path, monkeypatch):
    world = World(answer("billing"), answer("technical"))
    app = asyncio.run(build(tmp_path, monkeypatch, world, check_share=1.0, stand_in={}))
    app.stand_in.exam(TASK, LOCAL, cases("billing", 60), "people")
    other = asyncio.run(build(tmp_path, monkeypatch, world, stand_in={})).stand_in
    logged = []
    monkeypatch.setattr(app._router.audit_logger._logger, "log", logged.append)

    def full(*_):
        raise OSError("no space left")

    with monkeypatch.context() as patch:
        patch.setattr("os.pwrite", full)
        [lost] = ask(app)
        # Nothing could be written, so the others can't know yet.
        assert other.works(TASK, "billing", LOCAL)
    [later] = ask(app)

    for result in (lost, later):
        assert "technical" in result.output["content"]
        assert result.status.value == "degraded"
    assert [entry.details["is_degraded"] for entry in logged] == [True, True]
    assert all("stand_in_record_unavailable" in entry.details["error_detail"] for entry in logged)
    assert not other.works(TASK, "billing", LOCAL)


@pytest.mark.parametrize("setting", ["kind_field", "request_field", "match_fields"])
def test_the_kind_must_be_a_field_the_task_has(tmp_path, monkeypatch, setting):
    config = yaml.safe_load(EXAMPLE.read_text())
    config["stand_in"] = {setting: ["categry"] if setting == "match_fields" else "categry"}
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
