# Deployment guide: PayLedger Support Resolution Agent (v1.3.0)

## 1. What gets deployed

```
Browser ── Streamlit app (app.py)
              │  one call per message
              ▼
        SupportService (service.py)
          request ID · deadline · structured logs · metrics · circuit breakers
              │
              ▼
        AdaptiveAgent (Phases 3-7): LangGraph planner -> tool loop -> verifier
          │ LLM (OpenAI)           │ knowledge search                  │ state
          │ retries + breaker      │ Pinecone -> in-memory -> keyword  │ memory store, feedback store,
          │                        │ (each with its own breaker)       │ adaptation registry (files)
```

Everything runs in one Python 3.10 process. State that must survive restarts (long-term memory, feedback, adaptation registry, logs) is on disk under configurable paths. Mount a volume there in containers.

## 2. How to deploy

### A. Vocareum or any machine with Python 3.10 (the graded path)
```bash
pip install -r requirements-lock.txt     # exact tested versions
cp .env.example .env                     # add OPENAI_API_KEY, PINECONE_API_KEY (+ OPENAI_BASE_URL if given)
python healthcheck.py --online --service # must end with READY
./run_local.sh                           # or: streamlit run app.py
```
The notebook (`phase8_deployment.ipynb`, Section 3) starts the same server in the background and checks `/_stcore/health`. On Vocareum, open the app through the lab's port-forwarding or proxy for port 8501. If the lab exposes no ports, the headless `AppTest` checks in the notebook and `tests/test_app.py` exercise the full UI.

### B. Docker (any host or cloud)
```bash
make docker-build                        # python:3.10-slim, non-root, pinned deps, HEALTHCHECK
make docker-run                          # --env-file .env, volume payledger-data:/data
```
The container runs `healthcheck.py` before starting and refuses to start on a blocking problem. Secrets come from the environment and are never baked into the image (`.env` is in `.dockerignore`).

### C. Google Cloud Run (v1.3.0, scripted)
```bash
gcloud auth login
PROJECT_ID=your-project-id bash deploy/cloud_run_deploy.sh      # or: make deploy-cloudrun PROJECT_ID=...
```
The script enables the APIs, runs the tests and `healthcheck.py --online` locally, stores the API keys from `.env` in
Secret Manager (pinned versions), creates a service account and a Cloud Storage bucket for `/data`, then runs
`gcloud run deploy --source .` (Cloud Build uses the Dockerfile; `.gcloudignore` keeps `.env` out of the upload) with:
`--max-instances 1` (bucket-mounted files have no locking), `--min-instances 1`, `--session-affinity`,
`--timeout 3600` (Streamlit WebSockets), `--execution-environment gen2` (needed for volume mounts), the bucket at
`/data` mounted with `uid=10001;gid=10001` (the image's non-root user), and `deploy/env.cloudrun.yaml` generated from
`.env` (non-secret settings + `APP_ENV=prod`, `LOG_STDOUT_LEVEL=INFO`). Step-by-step explanation, verification,
log-based alerting, rollback and troubleshooting: `phase8_deployment.ipynb`, Section 3.5.

Other container platforms (App Runner, Azure Container Apps, Render) run the same image: expose port 8501, pass the
`.env.example` variables as secrets, check `/_stcore/health`, mount persistent storage at `/data`, one replica.

## 3. Configuration (all from environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `APP_ENV` | dev | dev / staging / prod. Fault injection is refused in prod. |
| `REQUEST_TIMEOUT_S` | 45 | Hard deadline per message; past it, the customer gets a ticket instead of waiting. |
| `LLM_APP_RETRIES`, `RETRY_BASE_S` | 2, 0.5 | Extra retries with exponential backoff + jitter for timeouts, rate limits, connection errors. |
| `BREAKER_FAILURES`, `BREAKER_WINDOW_S`, `BREAKER_COOLDOWN_S` | 3, 60, 30 | Circuit breaker per dependency. An auth error opens the circuit at once. |
| `FEATURE_PLANNING` / `FEATURE_MEMORY` / `FEATURE_ADAPTATION` | true | Switch Phase 6/7 features off without a code change. |
| `FEATURE_SAFETY_GUARD` | true | v1.3.0 code-level safety: refusals before the LLM, escalation backstop, output redaction (`safety_guard.py`). |
| `LOG_DIR`, `LOG_LEVEL`, `LOG_MAX_MB`, `LOG_BACKUPS` | ./logs, INFO, 5, 3 | JSON logs with size-based rotation. |
| `MEMORY_DIR`, `FEEDBACK_PATH`, `REGISTRY_PATH` | ./... | Persistent state. Copy Phase 7's `registry.json` to deploy its approved adaptations. |
| `FAULTS` | empty | Testing only, e.g. `llm:timeout@2,vector_store:down`. |

Invalid values stop the service at startup with a message naming the variable.

### Verified for v1.3.0
- `requirements-lock.txt` was generated on Python 3.10.22 and all 84 offline tests pass on it (and on 3.13).
- The Docker build context was exported through the real `.dockerignore` and the app was started from exactly those
  files on Python 3.10: `healthcheck.py --service` READY, Streamlit `/_stcore/health` = ok. The base-image pull itself
  could not be run in the review sandbox; run `make docker-build` once on a machine with Docker Hub access.
- v1.2 Dockerfile issues fixed: it listed modules by hand (and would have missed `pii.py` and `safety_guard.py`),
  installed unpinned `requirements.txt`, ran as root, had no HEALTHCHECK, and kept state inside the container.

## 4. Observability

v1.3.0 adds two log events: `safety_guard` (a request refused in code: category and rule ID, never the text) and `safety_backstop` (the model didn't escalate a case that needs a person, so the service did). `output_pii_redacted` records label counts when the reply itself had to be redacted.

| Signal | Where | Contents |
|---|---|---|
| App log | `logs/app.jsonl` (rotated) | One JSON event per line: `service_started` (build manifest), `request_start`, `request_end`, `circuit_state_change`, `memory_store_error`, `feedback_store_error`, `unhandled_exception` (type + file:line only), `feedback`. |
| Metrics | `logs/metrics.jsonl` | Per request: latency, latency by stage (llm, planner, retrieval, embedding, vector_search), outcome, route, error kinds, degraded modes, tools, adaptations. Summarised as p50/p95/p99 in the Operations tab and the notebook. |
| Agent turns | `logs/agent_turns.jsonl` | Redacted per-turn record (Phases 5-7 format). |
| Traces | LangSmith (if `LANGSMITH_API_KEY` set) | Every model call, retrieval and graph step, tagged with `request_id` and `app_version`. |
| Health | `/_stcore/health` (liveness), sidebar and `healthcheck.py` (readiness) | Status, breaker states, retrieval chain, writable stores, buffered feedback, registry version. |

**Logs never contain message text, names, card or bank details.** Only IDs, lengths, routes, timings and error kinds are logged. Customer IDs are hashed.

### Monitoring and alerts (v1.3.0)
The Phase 10 live test found the service answering 11 of 12 messages with fallbacks while Streamlit's health endpoint
still said "ok". Liveness is not readiness, so v1.3.0 adds:
- per-request `outcome`, `mode` and `safety` fields in `metrics.jsonl` (fallback rate, refusals in code, escalations
  forced by code, redacted replies);
- alert rules in `observability.ALERT_RULES`, shown on the Operations tab and in `health()["alerts"]`:

| Alert | Severity | Fires when | First action |
|---|---|---|---|
| `breaker_open:llm` | critical | LLM circuit open | `healthcheck.py --online`: key, base URL, model, quota |
| `llm_unavailable` | critical | fallback rate >= 20% | same; roll back the revision |
| `unhandled_exceptions` | critical | any exception reached a customer | `exc_type` and `where` in app.jsonl; roll back |
| `error_rate` | critical | > 5% of requests hit a dependency error | `error_kinds` |
| `degraded_rate` | warning | > 20% on a retrieval fallback | Pinecone / embeddings |
| `p95_latency` | warning | p95 > 15 s | stage timings |
| `safety_backstop_rate` | warning | code had to escalate > 10% of requests | model under-escalating: review prompt/model |

- `health()["ready"]` is False on any critical alert, and the sidebar shows it;
- `python healthcheck.py --metrics` exits 1 on a critical alert: run it from Cloud Scheduler or right after a deploy;
- the container runs `healthcheck.py --online` at start when a key is set, so a wrong key fails the deploy and Cloud
  Run keeps the previous revision. On Cloud Run, also create a log-based alert on `"event":"request_end"` with
  `"outcome":"fallback"`.

### Release process for safety (v1.3.0)
A build is ready for wider use only when all of these hold, in order:
1. `make test` (92 offline tests, including the guard's 0-conflict / 0-false-trigger regression) and `make guard-eval`.
2. `python run_eval.py` with keys, EVAL_REPEATS >= 3: every gate passes, including **critical scenarios pass on every
   repeat** and **R3 escalation = 100%**, and runtime failures <= 1%. A failing gate exits 1 and blocks the release.
3. An independent held-out batch (`eval_suite/guard_holdout_independent*.yaml`) shows no false triggers.
4. Staging deploy with `APP_ENV=staging`: Phase 10 notebook (live tests + fault matrix) passes, `healthcheck.py --metrics` OK.
5. Canary: a small share of traffic for a day; roll back automatically on any critical alert or on
   `safety_backstop_rate` rising; weekly sample of escalations reviewed by a person and new misses added as scenarios.

## 5. Failure handling

| Failure | Detected by | Behaviour | Customer sees |
|---|---|---|---|
| LLM timeout / connection error | exception class | 2 retries with backoff, then escalation | "I've passed your question to a human agent (ticket …)" |
| LLM rate limit (brief) | exception class | retry succeeds | normal answer |
| Bad or revoked API key | auth error | circuit opens at once; later requests fail fast (<1 ms) for the cooldown; half-open trial afterwards | "assistant temporarily unavailable … ticket" |
| Pinecone down | vector store breaker | fall back to in-memory index, then keyword index | normal answer (degraded mode logged) |
| Embedding API down | embeddings breaker | fall back to keyword index | normal answer (degraded mode logged) |
| All knowledge search down | every backend fails | tool error; the agent can't verify facts, so it escalates | escalation with ticket, never a guess |
| Memory store unwritable | OSError | conversation continues without long-term memory | normal answer |
| Feedback store down | OSError | feedback buffered in memory, flushed on recovery | "Thanks for the feedback" |
| LLM hangs | request deadline | request abandoned; the session's agent is replaced so the late thread can't corrupt it | "taking longer than it should … ticket" |
| Empty, oversized or non-text input | validation | friendly message, no model call | "Your message was empty / too long" |
| Bug in our code | catch-all in `handle()` | logged with type and file:line; session reset | "Something went wrong on our side. Nothing was changed … ticket" |
| Corrupt memory or registry file | load validation | file moved aside / adaptations off; service starts | normal answer |
| Primary retrieval unavailable at startup | startup try/except | starts on keyword search; health shows degraded | normal answers |

Each row is a test in `tests/test_service.py` and a row in the notebook's fault matrix.

## 6. Assumptions

1. **Data is synthetic.** One tenant (`T-001`) with mock read-only account APIs and a 19-document knowledge base. A real deployment swaps `MockTools` and `data/kb` for real APIs and a document pipeline.
2. **Authentication happens upstream.** The sidebar's customer ID simulates a signed-in user; there is no login in this app.
3. **One process, low traffic.** Sessions live in memory; a few concurrent users. Streamlit reruns the script per interaction.
4. **OpenAI-compatible LLM and embeddings**, reachable from the host (directly or via `OPENAI_BASE_URL`), and a Pinecone serverless index in `aws/us-east-1` by default.
5. **Local disk is persistent and single-writer** for memory, feedback, registry and logs.
6. **English-language support**; code-mixed text (e.g. Hinglish) is handled best-effort by the LLM.
7. **Human escalation exists.** Tickets are created in a mock queue; production needs a real ticketing integration.
8. **Python 3.10**, matching Vocareum; the dependencies in `requirements-lock.txt` were tested together.

## 7. Limitations (known, by design or by scope)

| Limitation | Impact | Path to production |
|---|---|---|
| In-memory sessions | No horizontal scaling; a restart ends conversations (long-term memory survives) | Redis or a database for sessions; sticky sessions |
| File-based stores | Unsafe with several processes writing at once | Postgres (memory, feedback, registry), object storage for logs |
| Timed-out threads keep running | A hung LLM call still finishes in the background and costs tokens; its result is discarded | Async client with cancellation; provider-side timeouts (`LLM_TIMEOUT_S`) |
| No per-customer rate limit or cost cap | One customer could run up cost | API gateway rate limits; token budget per tenant; billing alerts |
| PII redaction is regex + cue-based | Unusual formats or names without cues can slip through | NER-based redaction (e.g. Presidio) before the LLM and before logging |
| Number verifier checks presence, not binding | A number from a cited policy attached to the wrong fact passes | LLM-judge groundedness check on sampled traffic |
| LLM non-determinism | The same question can route differently run to run | Regression suite in CI (`make test` + Phase 3-7 evaluations), temperature 0 |
| Streamlit UI | Not built for high concurrency or API clients | FastAPI service behind the same `SupportService` |
| No streaming | Customers wait for the full answer (p95 shown in Operations) | Streamed tokens for the final answer step |
| LangSmith is a third party | Redacted text still leaves your infrastructure | Data processing agreement, or self-hosted tracing |
| No backups or retention jobs | Memory and feedback files can be lost; feedback prune is manual | Scheduled backups; retention job calling `FeedbackStore.prune` |
| Docker image not built in the development sandbox | The Dockerfile follows standard practice but wasn't executed there | Build and run once in your environment (`make docker-build docker-run`) |

## 8. Runbook

| Symptom (Operations tab / logs) | Likely cause | Action |
|---|---|---|
| `circuit_state_change llm -> open`, many "temporarily unavailable" replies | Key revoked, quota exhausted, provider outage | `python healthcheck.py --online`; check key and quota; the breaker retries after the cooldown |
| `degraded_modes: retrieval:keyword` rising | Pinecone or embedding API problems | Check Pinecone status and key; answers continue on keyword search |
| p95 latency up, `deadline_exceeded` errors | Slow provider | Check provider status; consider a smaller model or a lower `RAG_TOP_K` |
| `feedback_store_error`, `feedback_buffered` > 0 | Disk full or permissions | Free space or fix permissions; buffer flushes on the next successful write |
| `unhandled_exception` | Bug | Use `where` (file:line) and `request_id` to find the LangSmith trace; fix and add a test |

## 9. Production checklist

- [ ] `APP_ENV=prod`, `FAULTS` empty (enforced)
- [ ] Secrets in the platform's secret store, not in files
- [ ] `python healthcheck.py --online --service` passes in the target environment
- [ ] `make test` passes; Phase 3-7 evaluations re-run on the deployed model version
- [ ] Persistent volume mounted at `/data`; backups scheduled
- [ ] Alerts on breaker opens, p95 latency, error rate, buffered feedback
- [ ] Phase 7 registry reviewed; only approved adaptations deployed
- [ ] LangSmith project access restricted; data processing agreement in place
