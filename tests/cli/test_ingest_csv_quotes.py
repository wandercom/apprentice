"""Check CSV quoting through the ingest command and its on-disk training store."""

import json
from pathlib import Path

import pytest

from apprentice import config_loader
from apprentice.cli import cli


@pytest.fixture
def ingest(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "signal", None)
    monkeypatch.setattr(cli, "configure_logging", lambda verbose: None)
    monkeypatch.setattr(config_loader, "_UNRESOLVED_VARS", [])
    Path("apprentice.yaml").write_text(
        """\
provider: {api_base_url: "https://remote.invalid", api_key: dummy, model: test}
local_model: {endpoint: "http://local.invalid", model_name: test}
tasks:
  - task_name: sort_mail
    prompt_template: "Sort {item}"
    input_schema: [{name: item, type: string}]
    output_schema: [{name: category, type: string}]
    evaluators: [{type: exact_match, match_fields: [{name: category}]}]
    thresholds: {local_ready: 0.7, local_only: 0.9}
budget:
  max_daily_cost_usd: 1.0
  max_monthly_cost_usd: 10.0
  cost_per_input_token: 0.00001
  cost_per_output_token: 0.00002
finetuning: {backend: local_lora, model_base: test}
audit: {}
training_data: {storage_dir: store}
""",
        encoding="utf-8",
    )

    def run(rows, *, header_end="\n"):
        Path("batch.csv").write_text(f"task_type,input,output{header_end}{rows}", encoding="utf-8", newline="")
        code = cli.main(["ingest", "batch.csv"])
        return code, capsys.readouterr()

    return run


def stored_pairs():
    lines = Path("store/sort_mail.jsonl").read_text(encoding="utf-8").splitlines()
    return [(row["input"], row["output"]) for row in map(json.loads, lines)]


def test_unclosed_quote_rejects_whole_batch(ingest):
    code, output = ingest("sort_mail,letter,mail\n")
    assert code == 0, output.err
    assert stored_pairs() == [("letter", "mail")]
    stored = Path("store/sort_mail.jsonl")
    before = stored.read_bytes()

    code, output = ingest(
        "sort_mail,postcard,mail\n"
        'sort_mail,invoice,"billing\n'
        "sort_mail,key,access\n"
    )

    assert code == 1
    assert "CSV parse error" in output.err
    assert "unexpected end of data" in output.err
    assert "Loaded" not in output.out
    assert stored.read_bytes() == before


def test_closed_quote_imports_three_separate_examples(ingest):
    code, output = ingest(
        "sort_mail,postcard,mail\n"
        'sort_mail,invoice,"billing"\n'
        "sort_mail,key,access\n"
    )

    assert code == 0, output.err
    assert "Loaded 3 examples across 1 task(s)" in output.out
    assert stored_pairs() == [("postcard", "mail"), ("invoice", "billing"), ("key", "access")]


@pytest.mark.parametrize("line_break", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_quoted_multiline_answer_preserves_comma_and_newline(ingest, line_break):
    answer = f"billing,{line_break}check total"
    code, output = ingest(
        f'sort_mail,invoice,"{answer}"\n'
        "sort_mail,key,access\n"
    )

    assert code == 0, output.err
    assert stored_pairs() == [("invoice", answer), ("key", "access")]


@pytest.mark.parametrize(
    "unfinished",
    ['sort_mail,invoice,"see ""receipt""', 'sort_mail,"invoice,billing\nsort_mail,key,access'],
    ids=["escaped-quote-at-eof", "unclosed-input"],
)
def test_truncated_field_without_final_newline_rejects_previous_row(ingest, unfinished):
    code, output = ingest("sort_mail,postcard,mail\n" + unfinished)

    assert code == 1
    assert "CSV" in output.err
    assert not any(path.read_bytes() for path in Path("store").glob("*.jsonl"))


def test_record_like_line_inside_answer_and_closing_quote_at_eof(ingest):
    code, output = ingest('sort_mail,invoice,"billing,\nsort_mail,key,access\nsee ""receipt"""')

    assert code == 0, output.err
    assert stored_pairs() == [("invoice", 'billing,\nsort_mail,key,access\nsee "receipt"')]


@pytest.mark.parametrize("line_break", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_long_multiline_answer_imports_as_one_record(ingest, line_break):
    # This manifest has 125,999 characters with LF and 132,998 with CRLF.
    lines = [f"item-{i:04d},billing" for i in range(7000)]
    answer = line_break.join(lines)
    code, output = ingest(f'sort_mail,manifest,"{answer}"{line_break}', header_end=line_break)

    assert code == 0, output.err
    assert [(item, text.splitlines()) for item, text in stored_pairs()] == [("manifest", lines)]
