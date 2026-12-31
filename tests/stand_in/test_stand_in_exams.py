"""The stand-in earns one kind of request at a time, and loses it on one mistake."""

import json

import pytest
from stand_in_helpers import COSTLY, TASK, answer, cases, compare, gate_at

from apprentice.stand_in import ExamCase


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


def test_strange_requests_taken_for_a_kind_are_mistakes_in_that_kind(gate):
    # Every real billing request is right. The model also takes a tenth of the
    # requests it has never seen for billing, in answers that look fine.
    strange = [ExamCase(f"strange-{i}", answer("billing"), False) for i in range(12)]
    gate.exam(TASK, "v1", cases("billing", 60) + strange, "people")
    assert not gate.works(TASK, "billing", "v1")


def test_the_caller_can_name_the_kind_of_request(tmp_path):
    gate = gate_at(tmp_path / "record.jsonl", request_field="topic")
    mine = answer("billing")
    assert gate.kind_of(TASK, mine, {"topic": "invoice"}) == "invoice / billing"
    assert gate.kind_of(TASK, mine, {"topic": " "}) is None
    assert gate.kind_of(TASK, mine, {}) is None

    gate.exam(TASK, "v1", cases("billing", 60, request={"topic": "invoice"}), "people")
    assert gate.works(TASK, gate.kind_of(TASK, mine, {"topic": "invoice"}), "v1")
    assert not gate.works(TASK, gate.kind_of(TASK, mine, {"topic": "never seen"}), "v1")


@pytest.mark.parametrize("mine", ["", "billing", "[]", '{"category": "billing"}', '{"category": 3, "priority": "3"}'])
def test_an_answer_that_does_not_fit_the_task_has_no_kind(tmp_path, mine):
    tasks = {TASK: {"output": ["category", "priority"]}}
    gate = gate_at(tmp_path / "record.jsonl", tasks=tasks)
    assert gate.kind_of(TASK, answer("billing"), {}) == "billing"
    assert gate.kind_of(TASK, mine, {}) is None


@pytest.mark.parametrize("change", [
    {"mark": 0.95}, {"risk": 0.01}, {"match_fields": ["category"]},
    {"tasks": {TASK: {"prompt_template": "new words"}}}, {"in_front": "word rules 1"},
], ids=lambda change: next(iter(change)))
def test_a_pass_ends_when_what_it_proved_changes(tmp_path, change):
    path = tmp_path / "record.jsonl"
    before = {"tasks": {TASK: {"prompt_template": "old words"}}}
    gate_at(path, **before).exam(TASK, "v1", cases("billing", 60), "people")
    assert gate_at(path, **before, check_share=0.5).works(TASK, "billing", "v1")
    assert not gate_at(path, **{**before, **change}).works(TASK, "billing", "v1")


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
    assert not compare(gate, "r1", mine, costly)
    assert gate.works(TASK, "billing", "v1")
    compare(gate, "r2", mine, costly)
    assert not gate.works(TASK, "billing", "v1")
    gate.settle("r1", True, "people")
    assert gate.works(TASK, "billing", "v1")


@pytest.mark.parametrize("costly", ["billing", "[]", '{"priority": "3"}', '{"category": null}'])
def test_a_costly_answer_without_the_field_never_counts_as_the_same(tmp_path, costly):
    gate = gate_at(tmp_path / "record.jsonl", match_fields=["category"])
    assert gate.kind_of(TASK, '{"priority": "3"}', {}) is None
    assert not compare(gate, "r1", answer("billing"), costly)


def test_another_exam_keeps_the_cases_that_still_wait(tmp_path):
    path = tmp_path / "record.jsonl"
    gate = gate_at(path, max_waiting=1)
    gate.exam(TASK, "v1", cases("billing", 60), "people")
    compare(gate, "r1", answer("billing"), answer("account"))

    gate.exam(TASK, "v1", cases("billing", 60, start=60), "people")
    assert not gate.works(TASK, "billing", "v1")

    # Somebody settles it late, after a restart, with both answers in view.
    waiting = gate_at(path).report(TASK, "v1")["billing"].waiting
    assert waiting == {"r1": ("a message", answer("billing"), answer("account"))}
    assert gate_at(path).settle("r1", False, "the customer").state == "withdrawn"
    assert not gate_at(path).works(TASK, "billing", "v1")


def test_proof_goes_out_of_date(tmp_path):
    now = [0.0]
    gate = gate_at(tmp_path / "record.jsonl", clock=lambda: now[0], good_for_days=30)
    gate.exam(TASK, "v1", cases("billing", 60), "people")
    now[0] = 31 * 86_400
    assert not gate.works(TASK, "billing", "v1")
    assert not gate.any_working(TASK)




def test_some_answers_wait_for_a_person_even_when_both_models_agree(tmp_path):
    gate = gate_at(tmp_path / "record.jsonl", agreed_share=1.0)
    gate.exam(TASK, "v1", cases("billing", 60), "people")
    both = json.dumps({"category": "billing"})

    assert compare(gate, "r1", both, both)
    assert set(gate.report(TASK, "v1")["billing"].waiting) == {"r1"}

    # They were wrong together, and only a person can say so.
    assert gate.settle("r1", False, "people").state == "withdrawn"


def test_a_long_clean_record_does_not_excuse_a_new_mistake(gate):
    gate.exam(TASK, "v1", cases("billing", 1_000), "people")
    assert gate.check(TASK, "billing", "v1", "live-1", False, "people").state == "withdrawn"
