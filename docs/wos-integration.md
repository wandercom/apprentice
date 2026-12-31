# WOS Integration

Apprentice exposes HTTP endpoints for integration with the Wander Operating System (WOS).

## Endpoints

| Route | Method | Purpose | Semantics |
|-------|--------|---------|-----------|
| `/v1/events` | POST | Event ingestion | Fire-and-forget, always 200 |
| `/v1/feedback` | POST | Agent feedback | Returns `{status, match_score}` |
| `/v1/recommendations` | POST | Get recommendation | Returns `RecommendResult` or 503 |
| `/v1/skills` | GET | List skills | Returns configured tasks with phase/confidence |

## Authentication

All WOS endpoints respect the server's configured auth mode:

- **none** — No auth required (use behind firewall/VPC)
- **api-key** — `Authorization: Bearer <key>` header
- **jwt** — HS256 JWT via `Authorization: Bearer <token>`
- **hmac** — HMAC-SHA256 via `X-Signature` header

The `/health` endpoint always bypasses auth for load balancer probes.

## Data Flow

```
WOS Agent Action
       |
       v
  POST /v1/events   ──> TrainingDataStore.add_example()
       |                       |
       v                       v
  {status: "accepted"}    Background pipeline
                               |
                               v
                         Fine-tuning trigger
```

```
WOS Support Agent
       |
       v
  POST /v1/recommendations ──> Apprentice.run(skill, context)
       |                              |
       v                              v
  RecommendResult              Local or Remote model
       |
       v
  POST /v1/feedback ──> ConfidenceEngine.record_comparison()
       |
       v
  {status: "recorded", match_score: 0.85}
```

## Run the packaged ticket example

The [sample configuration](../examples/apprentice.yaml) registers `classify_ticket`.
Its [skill package](../examples/skill-package.yaml) maps `ticket.classified`
to a labeled example using `payload.input` and `payload.output`. The recommendation
asks about a second ticket using `context.text`.

Use **synthetic data only**. The client's UTF-8 JSON file contains two complete
request bodies. Supply an `event` with an `event_type` and a `recommendation` with
a `skill` and a `context` object. Omit `request_id` to let the server assign the
recommendation ID.

```json
{
  "event": {
    "event_type": "ticket.classified",
    "payload": {
      "ticket_id": "demo-1",
      "input": {"text": "Where can I download my invoice?"},
      "output": {"category": "billing", "priority": 3}
    }
  },
  "recommendation": {
    "skill": "classify_ticket",
    "context": {"text": "The export button opens a blank page."}
  }
}
```

To try this sample offline, run the following test from the repository root
with the development dependencies available. It sends the JSON above through
the four HTTP handlers in memory, uses a simulated model, and checks the stored
example and the single recorded acceptance. It needs no running server or API key.

```bash
python -m pytest tests/examples/test_wos_packaged_demo.py
```

For a local server, follow the [Quick Start](../README.md#quick-start) for
provider setup and run `apprentice --config apprentice.yaml serve` from `examples/`.
Save the JSON above as `wos-demo.json` in the repository root. In a second
terminal, run the client from that root.

```bash
python examples/wos_client.py --config wos-demo.json
```

Look for `'mapped': True` in the event response. HTTP 200 alone can also mean
the package had no matching event. With `--config`, the built-in client allows
180 seconds to read the recommendation response so the provider can retry.
Without options, the client keeps HTTPX's default timeouts. If you pass a
`client_factory` to `main()`, its timeouts apply with or without a config file.

After a successful recommendation, it sends one `accept` for the configured
skill using the returned `recommendation_id` as the feedback `request_id`.
Look for `'status': 'recorded'` and `'match_score': 1.0`, followed by the
skills list.

Keep local requests small. The example server reads up to 64 KiB once per
request, including headers. With `--config` the client sends each local HTTP
request in one write. TCP can still split a request, in which case the server
can return HTTP 400 for incomplete JSON.

### How the client handles configured data

The client checks both bodies for finite numbers and valid Unicode before
sending either request. The packaged event handler stores mapped fields
directly, so the client tokenizes the event data and recommendation context
first. It combines Apprentice's default sensitive field names with
`pii.sensitive_fields` from the `apprentice.yaml` beside the script.

When matching **sensitive field names**, the client ignores case, underscores,
whitespace and hyphens, including the Unicode hyphen (U+2010) and nonbreaking
hyphen (U+2011). It masks strings and JSON numbers under `phone`, `phone_number`,
`phoneNumber`, `mobile` and `telephone`. It preserves the spelling and structure
of dotted keys like `contact.PHONE` and nested objects like
`{"contact": {"phoneNumber": 2025550142}}`.

The client replaces **callback numbers** such as `202‑555‑0142`,
`+44 (0)20 7946 0142` and `+1 (202) 555-0142x17` with one token each. It keeps
the surrounding text and punctuation, even in `请回电12025550142。`. It matches
digits on the same line so an invoice reference like `#7654321` and a year
like `2026` on the next line stay intact.

For local callbacks, the client compares the digits in phone fields from
either request with those in the ticket text and recommendation context.
For example, `5550142`, `5550142.0`, `5.550142e6` and `"555-0142"` in
`metadata.phone` identify the same callback. The client masks `5550142`,
`555-0142` and `555.0142` in text while preserving unrelated seven-digit
references. It matches the main number separately from the extension, so
`5550142x17` and `555-0142 ext. 17` each become a single token.

The client replaces each **email address** separately, including
addresses separated by `，`, `、`, `/` or `|`. In
`mailto:demo@example.invalid?cc=copy@example.invalid`, it keeps `mailto:`
and `?cc=` and replaces both addresses. In `导出失败，demo@example.invalid`,
it keeps `导出失败，` so the model can still classify the issue.

The client also scans **JSON keys**. A recipient address such as
`回信@demo.invalid` becomes a token.
Its role (such as `cc`) stays intact even when the domain ends in `.email` or
`.name`. If two keys in one object would become identical, the client rejects
the file before sending anything. The event type, skill, request ID and
original JSON file stay unchanged. These patterns can miss uncommon formats,
so keep all example data synthetic.

## Event Types

Without `--config`, the client sends the original `message_received` event and
requests `guest_response`. The following mappings and requests describe that
chat integration.

| Event Type | Task Mapping | Source |
|------------|-------------|--------|
| `message_sent` | `guest_response` | Chat message from agent |
| `message_received` | `guest_response` | Chat message from guest |
| `conversation_status_changed` | `ticket_triage` | Status update |
| `task_created` | `ticket_triage` | New task created |
| `task_updated` | `ticket_triage` | Task modified |
| `refund_requested` | `refund_handling` | Refund initiated |
| `refund_decided` | `refund_handling` | Refund approved/rejected |
| `booking_modified` | `booking_modification` | Booking changed |
| `agent_assigned` | `escalation_detection` | Agent assigned to conversation |

## Sample Requests

### Emit Event

```bash
curl -X POST http://localhost:8710/v1/events \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_KEY" \
  -d '{
    "event_type": "message_sent",
    "conversation_id": "conv-abc123",
    "agent_id": "agent-1",
    "organization_id": "org-wander",
    "timestamp": "2024-01-15T10:30:00Z",
    "payload": {"message_id": "msg-1", "text": "Hello, how can I help?"}
  }'
```

### Get Recommendation

```bash
curl -X POST http://localhost:8710/v1/recommendations \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_KEY" \
  -d '{
    "skill": "guest_response",
    "context": {
      "conversation_id": "conv-abc123",
      "recent_messages": [{"role": "guest", "text": "When is check-in?"}]
    },
    "request_id": "req-001"
  }'
```

### Submit Feedback

```bash
curl -X POST http://localhost:8710/v1/feedback \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_KEY" \
  -d '{
    "request_id": "req-001",
    "skill": "guest_response",
    "feedback_type": "edit",
    "edited_output": {"text": "Check-in is at 4 PM. Let me know if you need early check-in!"}
  }'
```

### List Skills

```bash
curl http://localhost:8710/v1/skills \
  -H "Authorization: Bearer YOUR_KEY"
```
