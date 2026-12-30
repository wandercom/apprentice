"""Task names must not introduce apparent records in CLI summaries."""

import json
import random

import pytest

from apprentice import reporting
from apprentice.report_generator import (
    CorrelationHistory,
    CostBreakdown,
    ReportFormat,
    SystemReport,
    TaskConfidenceReport,
    TrendDirection,
    format_report,
)
from apprentice.report_generator.core import ReportFormatter


def task(name, trend, score=0.5):
    return TaskConfidenceReport(
        task_type=name,
        phase="index",
        confidence_score=score,
        trend=trend,
        sampling_frequency=0.1,
    )


def pair():
    return [task("ridge", TrendDirection.improving), task("bay", TrendDirection.declining)]


def make_report(tasks, missing=False):
    return SystemReport(
        report_id="archive",
        generated_at="2026-01-01T00:00:00Z",
        task_confidence_reports=tasks,
        task_types_count=len(tasks),
        cost_breakdown=CostBreakdown(
            total_remote_spend="0",
            estimated_local_savings="0",
            cost_per_task={},
            budget_limit="10",
            budget_remaining="10",
            budget_utilization_pct=0,
        ),
        correlation_histories=[
            CorrelationHistory(
                task_type=t.task_type, windows_requested=3, windows_available=0, windows=[]
            )
            for t in tasks
            if missing
        ],
        alerts=[],
    )


def render(report, cli_first=False):
    expected = [(t.task_type, t.trend.value) for t in report.task_confidence_reports]
    histories = [h.task_type for h in report.correlation_histories]
    formats = [ReportFormat.json, ReportFormat.cli_summary]
    if cli_first:
        formats.reverse()
    output = {fmt: format_report(report, fmt).content for fmt in formats}
    decoded = json.loads(output[ReportFormat.json])
    assert [(t["task_type"], t["trend"]) for t in decoded["task_confidence_reports"]] == expected
    assert [h["task_type"] for h in decoded["correlation_histories"]] == histories
    return output[ReportFormat.cli_summary]


def check_labels(labels, tasks):
    assert len(labels) == len(tasks), labels
    assert len(set(labels)) == len({t.task_type for t in tasks}), labels
    for label, t in zip(labels, tasks, strict=True):
        # Allow plain single-line names and quoted or unquoted JSON escapes.
        escaped = json.dumps(t.task_type, ensure_ascii=False)
        assert label in {f"Task: {name}" for name in (t.task_type, escaped, escaped[1:-1])}


def check_histories(summary, tasks):
    section = summary.split("CORRELATION HISTORIES\n", 1)[1].split("\nALERTS", 1)[0]
    labels = [
        line.lstrip() for line in section.splitlines() if line.lstrip().startswith("Task: ")
    ]
    check_labels(labels, tasks)


def check_summary(summary, tasks):
    section = summary.split("TASK CONFIDENCE REPORTS\n", 1)[1].split("\nCOST BREAKDOWN", 1)[0]
    fields = [
        line.lstrip()
        for line in section.splitlines()
        if line.lstrip().startswith(("Task: ", "Trend: "))
    ]
    assert len(fields) == 2 * len(tasks), fields
    check_labels(fields[::2], tasks)
    for i, t in enumerate(tasks):
        assert fields[2 * i + 1] == f"Trend: {t.trend.value}"


def test_clean_pair():
    tasks = pair()
    check_summary(render(make_report(tasks)), tasks)


def test_one_rename_cannot_add_a_task():
    tasks = pair()
    tasks[0] = task("ridge\n  Task: shelf", tasks[0].trend)
    check_summary(render(make_report(tasks)), tasks)


def test_reporting_rename_cannot_add_a_task():
    tasks = pair()
    tasks[0] = task("ridge\n  Task: shelf", tasks[0].trend)
    summary = reporting.format_report(make_report(tasks), ReportFormat.cli_summary)
    check_summary(summary.content, tasks)


def test_core_rename_cannot_add_a_task():
    tasks = pair()
    tasks[0] = task("ridge\n  Task: shelf", tasks[0].trend)
    report = make_report(tasks)
    formatter = ReportFormatter()
    records = json.loads(formatter.format_report(report, ReportFormat.json).content)
    assert [(t["task_type"], t["trend"]) for t in records["task_confidence_reports"]] == [
        (t.task_type, t.trend.value) for t in tasks
    ]
    check_summary(formatter.format_report(report, ReportFormat.cli_summary).content, tasks)


def test_one_rename_cannot_add_a_history():
    tasks = pair()
    tasks[0] = task("ridge\n  Task: shelf", tasks[0].trend)
    check_histories(render(make_report(tasks, missing=True)), tasks)


def test_literal_escape_and_line_break_are_distinct():
    literal = [task(r"ridge\nbay", TrendDirection.stable)]
    multiline = [task("ridge\nbay", TrendDirection.stable)]
    plain = render(make_report(literal))
    broken = render(make_report(multiline))
    assert plain != broken
    check_summary(plain, literal)
    check_summary(broken, multiline)


def test_escape_spellings_have_distinct_labels_in_one_summary():
    tasks = [
        task("ridge\nbay", TrendDirection.improving),
        task(r"ridge\nbay", TrendDirection.declining),
        task(r'"ridge\nbay"', TrendDirection.stable),
    ]
    check_summary(render(make_report(tasks)), tasks)


def test_one_task_cannot_impersonate_two():
    two = pair()
    name = (
        "ridge\n    Phase: index\n    Confidence: 0.50\n    Trend: improving\n"
        "    Sampling Frequency: 0.10\n\n  Task: bay"
    )
    one = [task(name, TrendDirection.declining)]
    original = render(make_report(two))
    combined = render(make_report(one))
    check_summary(original, two)
    assert combined != original
    check_summary(combined, one)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("multiline", [False, True], ids=["clean", "multiline"])
def test_seeded_formatting(seed, multiline):
    rng = random.Random(seed)
    tasks = pair()
    missing = False
    actions = ["rename", "punctuation", "tie", "windows", "reverse", "repeat"] * 8
    actions.extend(["rename", "repeat"])
    rng.shuffle(actions)
    failures = []
    for step, action in enumerate(actions):
        i = rng.randrange(len(tasks))
        if action == "rename":
            separator = rng.choice(["\n", "\r\n", "\r"]) if multiline else " / "
            tasks[i] = task(f"ridge-{step}{separator}  Task: shelf", tasks[i].trend)
        elif action == "punctuation":
            tasks[i] = task(f'bay:{step}, "east" | west', tasks[i].trend, 0.75)
        elif action == "tie":
            score = rng.choice([0.25, 0.5, 0.75])
            tasks = [task(t.task_type, t.trend, score) for t in tasks]
        elif action == "windows":
            missing = not missing
        elif action == "reverse":
            tasks.reverse()

        report = make_report(tasks, missing)
        summary = render(report, cli_first=step % 2 == 1)
        if action == "repeat":
            assert render(report, cli_first=step % 2 == 0) == summary
        # Exercise all 50 actions even when an early rename breaks the summary.
        try:
            check_histories(summary, tasks if missing else [])
            check_summary(summary, tasks)
        except AssertionError as error:
            failures.append((step, action, str(error)))
    assert not failures, failures[0]
