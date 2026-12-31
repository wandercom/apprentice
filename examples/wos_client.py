"""Example WOS client showing the event -> recommend -> feedback loop."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections.abc import Callable
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unicodedata import category
from urllib.parse import urlsplit

if TYPE_CHECKING:
    import httpx

_PACT_KEY = "PACT:examples_wos_client"

BASE_URL = "http://localhost:8710"
API_KEY = "your-api-key-here"

HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {API_KEY}",
}


def write_message(output: Callable[[str], None], message: str) -> None:
    try:
        output(message)
    except UnicodeEncodeError:
        output(message.encode("ascii", errors="backslashreplace").decode("ascii"))


def report_response(
    operation: str, response: httpx.Response, output: Callable[[str], None]
) -> bool:
    success = 200 <= response.status_code < 300
    body = response.json() if success else response.text
    write_message(output, f"{operation}: {response.status_code} {body}")
    return success


class _LocalConnection(HTTPConnection):
    """Keep the demo's headers and body together for the server's single read."""

    def send(self, data: bytes) -> None:
        # HTTPConnection.request calls send separately for the headers and body.
        self._pending.extend(data)

    def send_request(self, request: httpx.Request) -> None:
        self._pending = bytearray()
        target = request.url.raw_path.decode("ascii")
        super().request(request.method, target, request.content, dict(request.headers))
        super().send(self._pending)


def _send_local(request: httpx.Request) -> httpx.Response:
    import httpx

    timeout = request.extensions["timeout"]
    with closing(_LocalConnection(request.url.host, request.url.port, timeout=timeout["connect"])) as connection:
        connection.send_request(request)
        connection.sock.settimeout(timeout["read"])
        with connection.getresponse() as response:
            return httpx.Response(response.status, headers=response.getheaders(), content=response.read())


def create_client(*, local_demo: bool = False) -> httpx.AsyncClient:
    import httpx

    transport = None
    base = urlsplit(BASE_URL)
    if local_demo and base.scheme == "http" and base.hostname in {"localhost", "127.0.0.1", "::1"}:
        class LocalTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                return await asyncio.to_thread(_send_local, request)

        transport = LocalTransport()
    return httpx.AsyncClient(base_url=BASE_URL, headers=HEADERS, transport=transport)


def _field_key(path: str) -> str:
    """Match phoneNumber and phone_number alike without losing path boundaries."""
    return "".join(c for c in path.casefold() if not c.isspace() and c not in "_\u2212" and category(c) != "Pd")


def _sensitive_fields(sample: Path) -> set[str]:
    """Read the sample's PII policy without resolving provider credentials."""
    import yaml

    from apprentice.config_loader import PIIConfig
    from apprentice.pii_detection import FieldHeuristicStrategy
    from apprentice.pii_tokenizer import PIITokenizerConfig

    try:
        settings = yaml.safe_load(sample.read_text(encoding="utf-8"))
        pii = PIIConfig.model_validate(settings["pii"])
    except (KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid pii section in {sample.name}") from exc
    defaults = FieldHeuristicStrategy.DEFAULT_SENSITIVE_FIELDS.union(PIITokenizerConfig().sensitive_fields)
    return {_field_key(field) for field in defaults.union(pii.sensitive_fields)}


def _phone_pattern(callbacks: set[str]) -> str:
    """Match numbers within one line, including known callbacks from either request."""
    horizontal = r" \t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000"
    sep = rf"[{horizontal}.\u2010-\u2015\u2212-]"
    international = rf"\+(?:\d{{1,3}}{sep}?\(0\){sep}?)?\d(?:{sep}?\d){{7,14}}"
    grouped = rf"(?:(?:\+\d{{1,3}}|1){sep}?)?(?:\(\d{{2,4}}\)|\d{{3}}){sep}?\d{{3,4}}{sep}?\d{{4}}"
    extension = rf"[{horizontal}]*(?i:x|ext(?:ension)?\.?|#)[{horizontal}]*\d+"
    numbers = [international, grouped]
    for callback in sorted(callbacks, key=len, reverse=True):
        if len(re.findall(r"\d", callback)) >= 7:
            numbers.append(re.escape(callback))
        digits = re.findall(r"\d", re.sub(rf"(?<=\d){extension}$", "", callback))
        if 7 <= len(digits) <= 15:
            numbers.append((sep + "*").join(digits))
    return rf"(?<!\d)(?:{'|'.join(numbers)})(?:{extension})?(?!\d)"


def _tokenize_inputs(event: dict, request: dict, fields: set[str]) -> tuple[dict, dict]:
    """Protect configured data before the package handler stores mapped fields."""
    from apprentice.middleware import MiddlewareContext
    from apprentice.pii_tokenizer import PIITokenizer, PIITokenizerConfig

    keys: list[str] = []
    sensitive_paths: set[str] = set()
    callbacks: set[str] = set()
    # Reject non-finite numbers and lone surrogates in either body before posting.
    bodies = json.dumps((event, request), allow_nan=False, ensure_ascii=False)
    bodies.encode("utf-8")
    # Keep mailto query parameters and list separators outside each mailbox.
    punctuation = "".join(c for c in set(bodies) if not c.isascii() and category(c).startswith("P"))
    local_char = rf'[^\s@()<>\[\]:;,"\\/|?&={punctuation}]'
    email = rf"(?<!{local_char}){local_char}+@[\w.-]+\.[^\W\d_]{{2,}}"

    def prepare(value: Any, parent: str = "", key: str = "") -> Any:
        # A recipient address is one key, even if its domain ends in a
        # sensitive field name. Still check fields nested under that key.
        path = f"{parent}.{key}" if parent else key
        normalized = _field_key(path)
        leaf = normalized.rsplit(".", 1)[-1]
        if (normalized in fields or leaf in fields) and not re.fullmatch(email, key):
            sensitive_paths.add(path)
            if leaf in {"phone", "phonenumber", "mobile", "telephone"}:
                callback = int(value) if isinstance(value, float) and value.is_integer() else value
                if isinstance(callback, (str, int)):
                    callbacks.add(str(callback).strip())
            if value is not None and not isinstance(value, str):
                return json.dumps(value, sort_keys=True)
        if isinstance(value, dict):
            keys.extend(value)
            return {name: prepare(item, path, name) for name, item in value.items()}
        if isinstance(value, list):
            return [prepare(item, parent, key) for item in value]
        return value

    # Packages can map fields anywhere in the event. Keep routing names and
    # the optional request ID separate from the data to be tokenized.
    event_data = {key: value for key, value in event.items() if key != "event_type"}
    data = prepare({"event": event_data, "context": request["context"]})
    # The tokenizer only scans values. Scan keys as free text in the same
    # registry, keeping original paths intact for sensitive-field matching.
    data[""] = keys
    context = MiddlewareContext(request_id=request.get("request_id") or "", task_name=request["skill"], input_data=data)
    patterns = {"email": email, "phone": _phone_pattern(callbacks)}
    policy = PIITokenizerConfig(
        enabled_entity_types=[kind for kind in PIITokenizerConfig().enabled_entity_types if kind not in patterns],
        sensitive_fields=sorted(sensitive_paths),
        custom_patterns=patterns,
    )
    scanned = PIITokenizer(policy).pre_process(context).input_data
    names = dict(zip(keys, scanned.pop(""), strict=True))

    def replace_keys(value: Any) -> Any:
        if isinstance(value, dict):
            result = {names[key]: replace_keys(item) for key, item in value.items()}
            if len(result) != len(value):
                raise ValueError("duplicate JSON key after PII tokenization")
            return result
        if isinstance(value, list):
            return [replace_keys(item) for item in value]
        return value

    inputs = replace_keys(scanned)
    return (
        {"event_type": event["event_type"], **inputs["event"]},
        {**request, "context": inputs["context"]},
    )


def load_requests(config_path: Path | None) -> tuple[dict, dict]:
    """Validate and tokenize configured requests, or run the original chat demo."""
    if config_path is not None:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("expected a JSON object")
        event, request = config.get("event"), config.get("recommendation")
        if not isinstance(event, dict) or not isinstance(request, dict):
            raise ValueError("expected event and recommendation objects")
        for body, field in ((event, "event_type"), (request, "skill")):
            if not isinstance(body.get(field), str) or not body[field].strip():
                raise ValueError(f"expected a non-empty {field}")
        if not isinstance(request.get("context"), dict):
            raise ValueError("expected a recommendation.context object")
        fields = _sensitive_fields(Path(__file__).with_name("apprentice.yaml"))
        return _tokenize_inputs(event, request, fields)

    return (
        {
            "event_type": "message_received",
            "conversation_id": "conv-demo-1",
            "agent_id": "agent-42",
            "organization_id": "org-wander",
            "timestamp": "2024-01-15T10:30:00Z",
            "payload": {
                "message_id": "msg-100",
                "text": "When is check-in time?",
                "role": "GUEST",
            },
        },
        {
            "skill": "guest_response",
            "context": {
                "conversation_id": "conv-demo-1",
                "recent_messages": [{"role": "guest", "text": "When is check-in time?"}],
            },
            "request_id": "req-demo-1",
        },
    )


async def main(
    output: Callable[[str], None] = print,
    client_factory: Callable[[], httpx.AsyncClient] | None = None,
    *,
    config_path: Path | None = None,
) -> int:
    try:
        event, request = load_requests(config_path)
    except (OSError, ValueError, RecursionError) as exc:
        write_message(output, f"Invalid config: {exc}")
        return 1

    session = client_factory() if client_factory is not None else create_client(local_demo=config_path is not None)
    async with session as client:
        # 1. Emit an event (fire-and-forget)
        event_resp = await client.post("/v1/events", json=event)
        event_ok = report_response("Event", event_resp, output)

        # 2. Get a recommendation
        # Only the built-in configured demo needs four model attempts plus backoff.
        # Leave the chat demo and any injected client's timeout policy intact.
        options = {}
        if config_path is not None and client_factory is None:
            options["timeout"] = (5.0, 180.0, 5.0, 5.0)
        rec_resp = await client.post("/v1/recommendations", json=request, **options)
        if not 200 <= rec_resp.status_code < 300:
            write_message(output, f"Recommendation failed: {rec_resp.status_code}")
            return 1

        recommendation = rec_resp.json()
        write_message(output, f"Recommendation: {rec_resp.status_code} {recommendation}")

        # 3. Submit feedback on the recommendation
        feedback_resp = await client.post("/v1/feedback", json={
            "request_id": recommendation["recommendation_id"],
            "skill": request["skill"],
            "feedback_type": "accept",
        })
        feedback_ok = report_response("Feedback", feedback_resp, output)

        # 4. List skills
        skills_resp = await client.get("/v1/skills")
        skills_ok = report_response("Skills", skills_resp, output)
        return 0 if event_ok and feedback_ok and skills_ok else 1


def cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, help="JSON file with event and recommendation request bodies")
    args = parser.parse_args(argv)
    return asyncio.run(main(config_path=args.config))


if __name__ == "__main__":
    # runpy.run_path replaces only argv[0]. Ignore an embedding program's
    # inherited arguments. Embedders can call cli() with an explicit list.
    argv = sys.argv[1:]
    host_argv = getattr(sys, "orig_argv", sys.argv)
    if __loader__ is None and argv and argv == host_argv[-len(argv):]:
        argv = []
    if exit_code := cli(argv):
        raise SystemExit(exit_code)
