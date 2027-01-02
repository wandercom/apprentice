# Apprentice

**Train cheap models on expensive ones. Automatically. With receipts.**

Apprentice is an adaptive model distillation framework. It starts by routing every request to a frontier API (Claude, GPT, etc.), collects the outputs as training data, fine-tunes a local model, then progressively shifts traffic to it — while continuously verifying quality. The goal: replace a $15/M-token API with a $0 local model that produces equivalent results for your specific tasks.

## When to Use Apprentice

Apprentice works best for high-volume tasks like classification, extraction, routing, or summarization where you can measure agreement between models. For occasional requests, creative work, or tasks that require the frontier model's full reasoning ability, the infrastructure cost may outweigh the savings.

## Quick Start

Use Python 3.12+ and a [source checkout](https://github.com/wandercom/apprentice).
From the repository root, install the version that matches the example YAML files.

```bash
python -m pip install -e .
cd examples
```

[`apprentice.yaml`](examples/apprentice.yaml) loads [`skill-package.yaml`](examples/skill-package.yaml)
from the same directory. Set the environment variable referenced by `provider.api_key`
to your provider key, omitting the `env:` prefix from the variable name.
Run this code inside an async function with `examples/` as your working directory.

```python
from apprentice import Apprentice

app = await Apprentice.from_config("apprentice.yaml")
async with app:
    response = await app.run("classify_ticket", {
        "text": "My payment didn't go through",
    })
    print(response.output)
    print(response.source.value)  # "local" or "remote"
```

## How It Works

```
Request
  |
  v
Router ──────────────────────────────────────────────────────┐
  |                                                          |
  |  Phase 1: COLD START         Phase 2: REINFORCEMENT     |  Phase 3: STEADY STATE
  |  ┌─────────────────┐        ┌──────────────────────┐    |  ┌───────────────────┐
  |  │ Remote API only  │        │ Dual: local + remote │    |  │ Local model + spot │
  |  │ Collect examples │        │ Compare via evaluator│    |  │ checks via sampler │
  |  └────────┬────────┘        └──────────┬───────────┘    |  └────────┬──────────┘
  |           │                             │                |           │
  |           v                             v                |           v
  |     Training Data              Confidence Engine         |    Sampling Scheduler
  |           │                     (rolling window)         |    (adaptive frequency)
  |           v                             │                |           │
  |     Fine-Tuning                         v                |           v
  |     Orchestrator              Phase transition?  ────────┘   Correlation check
  |           │                   (0.85 correlation)               │
  |           v                                                    v
  |     Model Validator                                     Regress? → back to Phase 2
  └──────────────────────────────────────────────────────────────────┘
```

Each task advances independently. Once it has enough examples, Apprentice fine-tunes the local model and tracks agreement with the remote model over a rolling window. Agreement alone doesn't hand work to the local model: the remote one keeps answering, and the status shows the phase the score has reached as `score_phase`. To let the local model take over, see [Making the local model earn its work](#making-the-local-model-earn-its-work).

## PII Protection

Apprentice replaces sensitive data with tokens before it reaches models, training stores, or audit logs. Factory-built instances block remote calls unless the PII middleware certifies the request.

### Detection Modes

| Mode | Strategies | Latency | Dependencies |
|------|-----------|---------|-------------|
| `regex_only` (default) | Regex patterns + field heuristics | ~0.1ms | None |
| `hybrid` | Regex + field heuristics + NER model | ~50ms | `pip install apprentice-ai[ml]` |
| `ner_only` | NER model only | ~50ms | `pip install apprentice-ai[ml]` |

Regex patterns catch emails, phone numbers, SSNs, credit cards, IP addresses, API keys, and dates of birth. Field heuristics flag sensitive field names and learn from repeated detections and feedback. Named entity recognition (NER) finds names, locations, and organizations in free text.

```
Input data (may contain PII)
  │
  ├─ RegexDetectionStrategy        [confidence=1.0]
  ├─ FieldHeuristicStrategy        [confidence=0.9]
  └─ NERDetectionStrategy          [confidence=varies]
  │
  ▼
Merge + deduplicate (union, highest confidence wins overlaps)
  │
  ▼
Replace spans with opaque tokens → model sees __PII_EMAIL_a1b2c3__
  │
  ▼
Post-process: restore tokens → original PII for end user
```

### Configuration

```yaml
pii:
  enabled: true
  detection_mode: hybrid       # regex_only | hybrid | ner_only
  ner_model: dslim/bert-base-NER
  ner_device: cpu              # cpu | cuda
  ner_confidence_threshold: 0.7
  sensitive_fields:
    - email
    - phone
    - ssn
    - password
```

### Evaluation

```bash
# Ingest the ai4privacy/pii-masking-200k dataset
apprentice pii-ingest --dataset ai4privacy/pii-masking-200k --limit 1000

# Evaluate regex baseline
apprentice pii-evaluate --mode regex_only

# Evaluate hybrid (regex + NER)
apprentice pii-evaluate --mode hybrid
```

## CLI

| Command | Purpose |
|---------|---------|
| `apprentice run <config>` | Start the system (interactive or as HTTP server) |
| `apprentice serve <config>` | Start HTTP server with REST API |
| `apprentice status <config>` | Show phase, confidence, budget for each task |
| `apprentice report <config>` | Generate summary report with metrics |
| `apprentice ingest <file>` | Bulk ingest training data from file |
| `apprentice pii-ingest` | Download and ingest PII evaluation dataset |
| `apprentice pii-evaluate` | Evaluate PII detection against labeled data |

### HTTP Server Endpoints

When running `apprentice serve`, the following endpoints are available:

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Health check |
| `/v1/run` | POST | Submit a task request (core routing) |
| `/v1/status` | GET | System status |
| `/v1/status/{skill}` | GET | Per-skill phase and confidence |
| `/v1/report` | GET | Generate metrics report |
| `/v1/events` | POST | Ingest external events (fire-and-forget) |
| `/v1/feedback` | POST | Submit feedback on recommendations |
| `/v1/labeled-examples` | POST | Submit externally generated draft/final pairs |
| `/v1/constraints/check` | POST | Preflight package constraints |
| `/v1/recommendations` | POST | Request a recommendation for a skill |
| `/v1/skills` | GET | List configured skills with phase info |
| `/v1/skill-package` | GET | Inspect the loaded external skill package |
| `/v1/package-registry` | GET | Compact package/runtime registry metadata |
| `/v1/tools` | GET | Runtime-resolved package tools |
| `/v1/tools/call` | POST | Invoke supported package tools |
| `/v1/evaluators/run` | POST | Run supported package evaluators |

## Configuration

Save this standalone example as `apprentice.yaml`. The loader reads separate thresholds for each task and a shared budget of $10 per day and $150 per month. Before making requests, set `ANTHROPIC_API_KEY` in your environment and adjust the token costs to match your provider's rates.

```yaml
provider:
  api_base_url: https://api.anthropic.com
  api_key: "env:ANTHROPIC_API_KEY"
  model: "claude-sonnet-4-5-20250929"

local_model: {endpoint: "http://localhost:11434", model_name: "llama3.1:8b"}

tasks:
  - task_name: classify_ticket
    prompt_template: 'Classify this ticket. Return compact JSON with "category" then "priority" as strings. Ticket: {text}'
    input_schema: [{name: text, type: string}]
    output_schema: [{name: category, type: string}, {name: priority, type: string}]
    evaluators:
      - type: exact_match
        match_fields: [{name: category}, {name: priority}]
    min_training_examples: 50
    thresholds: {local_ready: 0.70, local_only: 0.85}

  - task_name: extract_entities
    prompt_template: 'Extract named entities. Return compact JSON with a comma-separated "entities" string. Text: {text}'
    input_schema: [{name: text, type: string}]
    output_schema: [{name: entities, type: string}]
    evaluators:
      - type: exact_match
        match_fields: [{name: entities}]
    min_training_examples: 100
    thresholds: {local_ready: 0.75, local_only: 0.90}

budget:
  max_daily_cost_usd: 10.00
  max_monthly_cost_usd: 150.00
  cost_per_input_token: 0.000003
  cost_per_output_token: 0.000015

finetuning: {backend: local_lora, model_base: "llama3.1:8b"}
audit: {log_path: .apprentice/audit.log}
training_data: {storage_dir: .apprentice/training_data/}
```

To start the HTTP server locally, run `apprentice --config apprentice.yaml serve --host 127.0.0.1 --port 8787`.

- **Phase changes** use the first task's settings for both tasks (50 examples, `local_ready` 0.70 and `local_only` 0.85). The loader reads the settings for `extract_entities` (100 examples, 0.75 and 0.90), but the server does not apply them.
- **Scoring** uses `exact_match` for both tasks. The loader requires `match_fields`, but the evaluator ignores them and compares the raw output strings. Equivalent JSON can score zero if whitespace or key order differs.
- **Fine-tuning** with `local_lora` is simulated. The server writes run metadata to `manifest.json` without training a model.

See [`examples/apprentice.yaml`](examples/apprentice.yaml) for more options.

### Making the local model earn its work

By default the local model is scored on how often it agrees with the remote one, and it answers when the budget runs out, whether or not it has earned that. Two settings change this:

- **`budget.on_exhausted: stop`** refuses the request when the money runs out, instead of using a local model that hasn't earned it.
- **`stand_in`** makes the local model earn each kind of request apart, by passing an exam on cases that a person or an outside record has settled. Neither model may settle a case. Everything it hasn't earned goes to the remote model.

```yaml
budget: {..., on_exhausted: stop}

stand_in:
  kind_field: category   # the output field that names the kind of request
  match_fields: [category]
  mark: 0.98             # it must be right at least this often...
  risk: 0.05             # ...with this much chance of being fooled
  check_share: 0.10      # requests that both models still answer
```

```python
from apprentice.factory import build_from_config
from apprentice.stand_in import ExamCase

app = await build_from_config("examples/stand_in.yaml")
gate = app.stand_in
gate.exam("classify_ticket", "llama3.1:8b", [ExamCase("t-1", '{"category": "billing"}', right=True), ...], settled_by="support team")
gate.report("classify_ticket", "llama3.1:8b")   # each kind, its mistakes and what waits to be settled
gate.settle(request_id, stand_in_right=False, settled_by="support team")
```

**Who names the kind.** With `kind_field`, the local model sorts its own requests, so the exam has to include the ones it misreads. Draw the cases at random from everything that arrives, strange requests too, and pass the local model's own answer to each. A strange request it takes for billing is then a mistake in billing. If your application already knows the kind of request, put it in the input and name that field in `request_field`; a request without it always goes to the remote model. An answer that isn't JSON with every required output field goes to the remote model as well; for a task answered in free text, mark no output field as required.

**Earning it.** With `mark: 0.98`, a kind needs 183 settled cases with no mistake to pass on the first try, and more on each later try. A pass belongs to one model name, one wording of the task and one set of rules, and ends when any of them changes, or after 90 days. Apprentice goes by the model's name, so give new weights a new name. If a faster path starts answering ahead of the local model, name it in `in_front`: the easy requests are gone, so every kind must pass again on what's left.

**Losing it.** One settled mistake takes the kind back at once, even for an answer that's about to go out. When both models answer and differ, the remote answer goes out and the case waits for somebody to settle it; so do some of the cases where they agree, since they can be wrong together, and every check that couldn't be made because the money was spent or the remote model was down. `report` shows each waiting case with the request and both answers. Five of them pause the kind. A new exam doesn't clear them.

**The record.** `.apprentice/stand_in.jsonl` is only ever added to, and several processes on one machine can share it. It holds the text of waiting cases, so protect it like the training data. The small `.lock` file beside it says whether the record is whole and how long it is. If a save is cut off, lines go missing or a result can't be saved, nothing counts as earned in any process, before or after a restart, and everything goes to the remote model. Answers from a process that knows its record can't be trusted carry the status `degraded`, and so do their audit entries. The log names the case that wasn't saved.

**What it can't promise.** If the disk refuses every write, even that mark, only the process that lost the result knows. It retries the mark on each request until it's saved. Until then, other processes that share the record go on trusting the old pass, and if this one dies first, so does its replacement. The same goes for an older copy of both files put back from a backup. So treat a `degraded` answer as an alarm: stop every process that shares the record, repair the disk, move both files away together, and hold the exams again before you start them.

Exams and settling are Python calls for now; the HTTP server has no route for them. [`examples/stand_in.yaml`](examples/stand_in.yaml) is a complete configuration.

### External Skill Packages

Keep private packages in your host application or deployment directory. See [`examples/skill-package.yaml`](examples/skill-package.yaml) for how to define skills, actions, constraints, tools, evaluators, and event mappings. Reference the package and any overlays in your launch configuration.

```yaml
skill_package:
  path: ~/MyProject/apprentice.conf.d/skill-package.yaml
  overlays:
    - ~/MyProject/apprentice.conf.d/prod.yaml
  environment: prod
```

Multiple independent packages can be composed at launch:

```yaml
skill_packages:
  - path: ~/ProjectA/apprentice.skill.yaml
  - path: ~/ProjectB/apprentice.skill.yaml
    overlays:
      - ~/ProjectB/apprentice.prod.yaml
```

Run it the same way from a shell, systemd unit, or launchd plist:

```bash
apprentice --config ~/MyProject/apprentice.yaml serve --host 127.0.0.1 --port 8710
```

Use the [HTTP endpoints](#http-server-endpoints) to discover tools, check constraints, and submit draft/final pairs. Pass `method` and `action` to `POST /v1/run`. Keep tenant IDs out of package files. A request for `tenant-1:classify_ticket` resolves to the package skill `classify_ticket`.

Before deployment, validate the package and review changes. The diff classifies them as breaking, warning, or safe.

```bash
apprentice package validate ~/MyProject/apprentice.skill.yaml \
  --overlay ~/MyProject/apprentice.prod.yaml \
  --environment prod

apprentice package inspect ~/MyProject/apprentice.skill.yaml --json
apprentice package diff ~/MyProject/apprentice.v2.yaml --compare-to ~/MyProject/apprentice.v1.yaml
```

The runtime resolves `auth_ref` from environment variables and redacts credentials in diagnostics. Only inert `builtin` tools can run with the default preflight client. HTTP, `cli`, `python`, and `mcp` tools require a host preflight client. The runtime lists unsupported tools but never executes them.

The factory saves package and schema versions, package ID, fingerprint, environment, overlays, and validation diagnostics in `.apprentice/package_registry.json`.

## Architecture

Seven compositions connect 21 [leaf components](src/apprentice/). In addition to the modules below, `router`, `sampling_scheduler`, and `budget_manager` control traffic and spending. `pii_tokenizer`, `pii_detection`, and `pii_evaluation` handle privacy.

| Composition | Children | Purpose |
|-------------|----------|---------|
| `config_and_registry` | config_loader, task_registry, data_models | Configuration + type system |
| `confidence_engine` | evaluators, phase_manager, rolling_window | Quality tracking pipeline |
| `external_interfaces` | remote_api_client, local_model_server | External service adapters |
| `training_pipeline` | training_data_store, fine_tuning_orchestrator, model_validator | Training lifecycle |
| `unified_interface` | apprentice_class, cli | User-facing API + CLI |
| `reporting` | audit_log, report_generator | Observability layer |
| `root` | all 6 compositions above | Full system composition root |

## Development

```bash
git clone https://github.com/jmcentire/apprentice.git
cd apprentice
make dev          # Install with dev + lint dependencies
make test         # Run all 2,628 tests (2,486 unit/integration + 142 smoke)
make test-quick   # Stop on first failure
make lint         # Run ruff linter
make lint-fix     # Auto-fix lint issues
make clean        # Remove build artifacts
```

The `tests/smoke/` directory contains 142 pact-generated smoke tests across 44 files, covering all 51 source modules. These tests verify every module imports correctly and every public function is callable. Generated via `pact adopt --dry-run`.

Requires Python 3.12+. Core dependencies: `pydantic`, `pyyaml`, `httpx`. Optional: `pip install apprentice-ai[ml]` for NER-based PII detection (adds `transformers`, `torch`, `datasets`).

## Built With

This project was built using [Pact](https://github.com/jmcentire/pact) — a contract-first multi-agent software engineering framework. Pact decomposed the task into 25 components, generated contracts and tests for each, then implemented them using iterative Claude Code sessions that write code, run tests, and fix failures autonomously.

## Background

Apprentice is one of three systems (alongside [Pact](https://github.com/jmcentire/pact) and Emergence) built to test the ideas in [Beyond Code: Context, Constraints, and the New Craft of Software](https://www.amazon.com/dp/B0GNLTXVC7). The book covers the coordination, verification, and specification problems that motivated these designs.

## License

MIT
