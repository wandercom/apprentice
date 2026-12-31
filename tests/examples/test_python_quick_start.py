"""Run the published Python quick starts without a config file or a model."""

import re
from html import unescape
from pathlib import Path
from textwrap import indent
from unittest.mock import AsyncMock, Mock

import pytest

from apprentice import Apprentice
from apprentice.apprentice_class import ModelSource, ResponseMetadata, RunStatus, TaskResponse


def quick_start_code(document):
    text = (Path(__file__).resolve().parents[2] / document).read_text(encoding="utf-8")
    if document == "README.md":
        section = text.partition("## Quick Start\n")[2].partition("\n## ")[0]
        block = re.search(r"```python\n(.*?)\n```", section, re.DOTALL)
        assert block, "Missing Python example in the README Quick Start"
        return block.group(1)

    library = re.search(r"# As a library(.*?)# As a CLI", text, re.DOTALL)
    assert library, "Missing library example in docs/index.html"
    return unescape(re.sub(r"</?span\b[^>]*>", "", library.group(1)))


class FakeApp:
    def __init__(self):
        self.events = []
        self.task = AsyncMock()

    async def __aenter__(self):
        self.events.append("enter")
        return self

    async def run(self, task_name, input_data):
        self.events.append(("run", task_name))
        assert isinstance(input_data, dict)
        assert isinstance(input_data["text"], str) and input_data["text"].strip()
        assert isinstance(input_data.get("metadata", ""), str)
        assert input_data.keys() <= {"text", "metadata"}
        return await self.task(input_data)

    async def __aexit__(self, exc_type, exc, traceback):
        self.events.append(("exit", exc_type))


@pytest.fixture(params=["README.md", "docs/index.html"])
def quick_start(request, monkeypatch):
    app = FakeApp()
    monkeypatch.setattr(Apprentice, "from_config", AsyncMock(return_value=app))
    monkeypatch.setattr(Apprentice, "create", Mock(side_effect=AssertionError("Use from_config for YAML")))

    document = request.param
    harness = "async def quick_start():\n" + indent(quick_start_code(document), "    ")
    namespace = {}
    exec(compile(harness, f"<{document}>", "exec"), namespace)
    return namespace["quick_start"], app


@pytest.mark.parametrize("source", [ModelSource.local, ModelSource.remote])
async def test_python_quick_start(quick_start, source, capsys):
    example, app = quick_start
    response = TaskResponse(
        task_name="classify_ticket",
        output={"content": '{"category": "billing", "priority": "3"}'},
        source=source,
        status=RunStatus.success,
        request_id="example-request",
        duration_ms=1.0,
        metadata=ResponseMetadata(
            model_id="example-model",
            cost_usd=0.0,
            retries=0,
            fallback_used=False,
            timestamp_utc="2025-01-01T00:00:00Z",
        ),
    )
    app.task.return_value = response

    await example()

    Apprentice.from_config.assert_awaited_once_with("apprentice.yaml")
    assert app.events == ["enter", ("run", "classify_ticket"), ("exit", None)]
    assert capsys.readouterr().out.splitlines() == [str(response.output), source.value]


async def test_quick_start_cleans_up_on_task_error(quick_start):
    example, app = quick_start
    app.task.side_effect = RuntimeError("Task unavailable")

    with pytest.raises(RuntimeError, match="Task unavailable"):
        await example()

    assert app.events == ["enter", ("run", "classify_ticket"), ("exit", RuntimeError)]
