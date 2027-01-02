"""Exercise both Python quick starts offline, including the shipped YAML files."""

import logging
import re
import shutil
from html import unescape
from pathlib import Path
from textwrap import indent
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import yaml

from apprentice import Apprentice
from apprentice.apprentice_class import ModelSource, ResponseMetadata, RunStatus, TaskResponse

ROOT = Path(__file__).resolve().parents[2]


def quick_start_blocks(document):
    text = (ROOT / document).read_text(encoding="utf-8")
    if document == "README.md":
        section = text.partition("## Quick Start\n")[2].partition("\n## ")[0]
        setup = re.search(r"```bash\n(.*?)\n```", section, re.DOTALL)
        assert setup, "Missing setup in the README Quick Start"
        block = re.search(r"```python\n(.*?)\n```", section, re.DOTALL)
        assert block, "Missing Python example in the README Quick Start"
        return setup.group(1), block.group(1)

    section = text.partition('id="quickstart"')[2].partition("</section>")[0]
    code = unescape(re.sub(r"</?span\b[^>]*>", "", section))
    library = re.search(r"<pre><code>(.*?)# As a library(.*?)# As a CLI", code, re.DOTALL)
    assert library, "Missing library example in docs/index.html"
    return library.groups()


@pytest.fixture(params=["README.md", "docs/index.html"])
def published_example(request):
    document = request.param
    setup, code = quick_start_blocks(document)
    harness = "async def quick_start():\n" + indent(code, "    ") + "\n    return app"
    namespace = {}
    exec(compile(harness, f"<{document}>", "exec"), namespace)
    return setup, namespace["quick_start"]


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


@pytest.fixture
def quick_start(published_example, monkeypatch):
    _, run_example = published_example
    app = FakeApp()
    monkeypatch.setattr(Apprentice, "from_config", AsyncMock(return_value=app))
    monkeypatch.setattr(Apprentice, "create", Mock(side_effect=AssertionError("Use from_config for YAML")))
    return run_example, app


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


@pytest.fixture
def example_files(tmp_path, monkeypatch):
    """Keep runtime files and provider configuration local to this test."""
    for filename in ("apprentice.yaml", "skill-package.yaml"):
        shutil.copyfile(ROOT / "examples" / filename, tmp_path / filename)
    monkeypatch.chdir(tmp_path)

    config = yaml.safe_load(Path("apprentice.yaml").read_text(encoding="utf-8"))
    key_ref = config["provider"]["api_key"]
    assert key_ref.startswith("env:")
    monkeypatch.setattr("os.environ", {key_ref.removeprefix("env:"): "example-only"})

    # The factory adds a file handler to a process-wide logger.
    audit = logging.getLogger("apprentice.audit")
    level = audit.level
    monkeypatch.setattr(audit, "handlers", [])
    monkeypatch.setattr(audit, "propagate", False)
    yield
    for handler in audit.handlers:
        handler.close()
    audit.setLevel(level)


async def test_quick_start_with_example_files(published_example, example_files, monkeypatch, capsys):
    """Use the checkout installed by CI and intercept only the model HTTP requests."""
    setup, run_example = published_example
    commands = [line for line in setup.splitlines() if line and not line.startswith("#")]
    assert commands == ["python -m pip install -e .", "cd examples"]
    content = '{"category": "billing", "priority": "3"}'

    async def send(_client, request, **kwargs):
        if request.method == "GET":
            return httpx.Response(200, json={"models": []})
        assert request.method == "POST"
        return httpx.Response(
            200,
            json={
                "model": "example-model",
                "content": [{"type": "text", "text": content}],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    app = await run_example()

    assert "classify_ticket" in app.task_names
    assert "classify_ticket" in app._skill_package.skill_names
    assert capsys.readouterr().out.splitlines() == [str({"content": content}), "remote"]
