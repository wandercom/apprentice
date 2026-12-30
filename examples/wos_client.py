"""Example WOS client showing the event -> recommend -> feedback loop."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING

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


def create_client() -> httpx.AsyncClient:
    import httpx

    return httpx.AsyncClient(base_url=BASE_URL, headers=HEADERS)


async def main(
    output: Callable[[str], None] = print,
    client_factory: Callable[[], httpx.AsyncClient] = create_client,
) -> int | None:
    async with client_factory() as client:
        # 1. Emit an event (fire-and-forget)
        event_resp = await client.post("/v1/events", json={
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
        })
        write_message(output, f"Event: {event_resp.status_code} {event_resp.json()}")

        # 2. Get a recommendation
        rec_resp = await client.post("/v1/recommendations", json={
            "skill": "guest_response",
            "context": {
                "conversation_id": "conv-demo-1",
                "recent_messages": [
                    {"role": "guest", "text": "When is check-in time?"},
                ],
            },
            "request_id": "req-demo-1",
        })
        if not 200 <= rec_resp.status_code < 300:
            write_message(output, f"Recommendation failed: {rec_resp.status_code}")
            return None

        recommendation = rec_resp.json()
        write_message(output, f"Recommendation: {rec_resp.status_code} {recommendation}")

        # 3. Submit feedback on the recommendation
        feedback_resp = await client.post("/v1/feedback", json={
            "request_id": recommendation["recommendation_id"],
            "skill": "guest_response",
            "feedback_type": "accept",
        })
        feedback_ok = report_response("Feedback", feedback_resp, output)

        # 4. List skills
        skills_resp = await client.get("/v1/skills")
        skills_ok = report_response("Skills", skills_resp, output)
        return 0 if feedback_ok and skills_ok else 1


if __name__ == "__main__":
    if exit_code := asyncio.run(main()):
        raise SystemExit(exit_code)
