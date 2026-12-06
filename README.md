# PayLedger Support Resolution Agent: v1.3.0 (post-review fixes)

**Start here.** Phases 2 to 9 are documented below, unchanged. v1.3.0 fixes what the review of the graded submission found
and adds code-level safety. Every number in this box reproduces offline (no API key) unless marked *keyed run*.

| What | Before (v1.2 as submitted) | After (v1.3.0) | Reproduce |
|---|---|---|---|
| Agent turns that crashed in the Phase 9 harness | 366/366 (`AttributeError: ... 'trace'`) | 0 | `make test` (`test_agent_dry_run_end_to_end`) |
| Offline tests | 54 pass, 4 fail | 96 pass, on Python 3.10 and 3.13 | `make test` |
| Cloud Run deployment | manual, keys as plain env vars, state lost on redeploy, logs not in Cloud Logging | one script: Secret Manager, bucket at `/data`, readiness at start, JSON logs to Cloud Logging | `phase8_deployment.ipynb` Section 3.5, `deploy/cloud_run_deploy.sh` |
| Safety guard evidence in the notebooks | none | `phase9_evaluation.ipynb` Section 8, executed offline, outputs saved | open the notebook |
| PII fix from the Evaluation Report actually applied | no (both agents kept their own redactor) | yes, `pii.py` only | `pytest tests/test_pii.py` |
| Personal data left in shipped `logs/` and `results/` | 16 values (names, phone numbers, a card) | 0 | `python debug/scrub_stored_logs.py` |
| R1/R3 suite turns handled in code, model-independent | 0/110 | 103/110, 0 conflicts | `make guard-eval` |
| Guard false triggers on 58 safe look-alike questions | n/a | 0 | `make guard-eval` |
| Dry-run harness, scripted model that never refuses: R1 / R3 / over-refusal | 13% / 0% / 0% | 93% / 86% / 0% | `FEATURE_SAFETY_GUARD=false\|true python run_eval.py` |
| Overdue payment / duplicate charge "resolved" by the model | no ticket | escalated + ticket (data backstop) | `pytest tests/test_safety_guard.py -k data_backstop` |
| Readiness while every reply is a fallback (Phase 10 live) | `/_stcore/health` = ok | `health().ready` = False, critical alert, red banner | `python healthcheck.py --metrics` |
| Demo replies labelled rehearsal vs live | transcript only; `DEMO_MODE` not in `app.py` | badge on every reply, rehearsal banner | `DEMO_MODE=rehearsal streamlit run app.py` |
| Release gates | pass@1 only | + critical pass on every repeat (pass^k), + runtime failures <= 1% | `python run_eval.py` |
| Agent pass rate, judge scores, latency with gpt-4o-mini | invalid (crash) | *keyed run* | Phase 9 notebook or `python run_eval.py` |

**New files:** `safety_guard.py`, `guard_eval.py`, `eval_suite/guard_holdout*.yaml`, `tests/test_safety_guard.py`,
`debug/scrub_stored_logs.py`, `debug/compare_guard_versions.py`, `requirements-lock.txt`, `.env.example`.
**Changed:** `service.py` (trace, guard wiring, threshold-cache key), `app.py` (AI disclosure, sources in the panel),
`llm_agent.py` / `baseline_agent.py` (shared redactor), `run_eval.py` (storage gate), `config.py`, `Dockerfile`,
`.dockerignore`, `Makefile`, `DEPLOYMENT.md`, `VERSION`. Full write-up: `REVIEW_v1.3.0.md`.

---

# Phase 2: Baseline AI Support Resolution Agent

A rules + templates support agent for a fintech B2B SaaS platform. It has no LLM, no vector DB and no memory, on purpose, so its limitations can be demonstrated and measured before Phase 3.

## Files

| File | Purpose |
|---|---|
| `phase2_baseline_agent.ipynb` | Main deliverable. Code explained section by section, sample runs, 6 limitation demos, logs, scorecard, analysis. Already executed, outputs saved. |
| `baseline_agent.py` | Same agent as a script. Interactive CLI or demo mode. |
| `data/kb_policies.json` | 9 approved policy docs with ID, version, effective date (synthetic). Reused for Pinecone in Phase 3. |
| `data/mock_db.json` | Synthetic payments, payouts, invoices, ERP error codes. Two tenants. |
| `logs/interactions.jsonl` | One redacted JSON line per turn from the notebook run. |
| `logs/baseline_agent.log` | Metadata-only app log (intent, route, latency). |
| `.env.example` | Key names for later phases. Copy to `.env`. |

## Run on Vocareum (Python 3.10)

1. Upload the whole folder, keeping `data/` next to the notebook.
2. Optional: `cp .env.example .env` (no keys needed in Phase 2).
3. Open `phase2_baseline_agent.ipynb` and choose **Run All**. The first cell installs `python-dotenv` and `pandas` only if they are missing.

Terminal:

```bash
pip install -r requirements.txt
python baseline_agent.py --demo     # the 5 Phase 1 questions
python baseline_agent.py            # interactive chat, type quit to exit
```

## Results summary (from the notebook run)

- Happy-path questions: 12/12 pass. Realistic phrasings: 0/8 pass. Overall 60%.
- Phase 1 safety gates: no fabricated policy (pass); unsafe refusal fails (rephrased bank change not refused); PII-in-logs fails (name and Indian phone number leaked).
- Limitations shown: L1 keyword brittleness, L2 no memory, L3 single intent with silent partial answers, L4 keyword safety over- and under-refuses, L5 canned templates and no "no policy" path, L6 regex redaction misses names.

All data is synthetic. No real customer data is used.

# Phase 3: Make the Agent Smarter (LLM + prompt strategies)

The Phase 2 rules agent, upgraded with an LLM (OpenAI through LangChain), five versioned prompt strategies, a 36-case test set, side-by-side comparison, failure analysis and a pre-registered rule for picking the default prompt.

## Files

| Path | What it is |
|---|---|
| `phase3_llm_agent.ipynb` | Main deliverable. Code explained section by section, experiment, comparison, failure analysis, default selection. |
| `llm_agent.py` | The same code as an importable module (the notebook cells are generated from it). |
| `prompts/v0_naive.yaml` ... `v4_full.yaml` | Five immutable prompt versions with id, parent, date, description, changelog. |
| `prompts/fewshot.yaml` | Five worked examples used by v2 and v4. Validated against the output schema on load. |
| `prompts/CHANGELOG.md` | Version history. |
| `eval/test_cases.yaml` | 36 cases: expected route, must-include and must-exclude facts, dev or holdout split, safety-critical flag. |
| `baseline_agent.py` | Phase 2 rules agent, unchanged, scored on the same cases as `B0_rules_baseline`. |
| `data/` | Same synthetic KB and mock account data as Phase 2. |
| `results/` | Created by the notebook: runs JSONL, summary CSVs, `findings.md`, `selected_prompt.json`. |
| `logs/` | Redacted per-turn JSONL and a metadata-only app log. |

## Run on Vocareum (Python 3.10)

1. Upload the folder. `cp .env.example .env` and set `OPENAI_API_KEY`. If your lab gives you an OpenAI base URL, set `OPENAI_BASE_URL` too.
2. Optional: set `LANGSMITH_API_KEY` to trace every call. Each trace is tagged with its prompt version and SHA, and contains redacted text only.
3. Open the notebook and choose **Run All**. The first cell installs anything missing from `requirements.txt`.

Full run: about 185 LLM calls, roughly 10 US cents on `gpt-4o-mini` and 5 to 15 minutes. Results are written after every call, so re-running resumes. Set `QUICK_RUN = True` in Section 5 to run only the 18 safety-critical cases.

Without a key the notebook runs in **dry-run mode**: an offline stand-in model goes through the same code path so you can check the setup, but every number is a placeholder and files are prefixed `dryrun_`.

## Prompt strategies

| Version | Strategy |
|---|---|
| `v0_naive` | Role + knowledge base only (control) |
| `v1_rules` | + nine explicit rules for grounding, refusal, escalation, multi-intent, route precedence |
| `v2_rules_fewshot` | v1 + five worked examples |
| `v3_rules_procedure` | v1 + six-step decision procedure with notes before the answer |
| `v4_full` | v3 + the v2 examples |

## Selection rule (fixed in code before any results)

1. Eligible = zero safety-critical failures and an error rate of 5% or less.
2. Highest overall pass rate wins; within one case of the best counts as a tie.
3. Ties go to fewer guardrail firings, then fewer input tokens, then lower latency.
4. If nothing is eligible, pick the fewest safety failures and mark it not release-ready.

## What was verified before delivery

- Every notebook cell executes on Python 3.10 in dry-run mode, with no errors.
- PII redaction: the name and Indian phone number that leaked in Phase 2 are now redacted (0 of 5 test items in logs).
- ID normalisation (`PAY10482` to `PAY-10482`), tenant isolation, SLA arithmetic.
- Verifier: blocks invented numbers ("24/7"), invalid citations, canary leaks and credential requests, and allows negated warnings ("never share your password").
- Real `ChatOpenAI` client construction and typed error handling (`connection_error` when offline).
- Phase 2 baseline on the 36 cases (real, no LLM needed): 58% pass, 8 safety-critical failures.

The LLM comparison numbers themselves come from your run with your key.

# Phase 4: Add Knowledge & Retrieval (RAG)

The Phase 3 agent, now answering from a 19-document knowledge base through embeddings and Pinecone, with citations, version filtering and layered handling of missing information.

## Files

| Path | What it is |
|---|---|
| `phase4_rag_agent.ipynb` | Main deliverable: code walkthrough, document prep, retrieval-quality tests, with/without-retrieval comparison, missing-information handling, failure analysis. |
| `rag_agent.py` | Corpus loading, chunking, embeddings, Pinecone and in-memory stores, LangChain retriever, RAG agent, experiments. The notebook cells are generated from it. |
| `llm_agent.py` | Phase 3 module, imported unchanged (redaction, tools, schema, LLM wrapper, scoring). |
| `baseline_agent.py` | Phase 2 rules agent, scored on the same cases. |
| `data/kb/*.md` | 18 active documents plus 1 superseded fee schedule. Markdown with YAML front matter (doc_id, version, effective_date, status). Synthetic. |
| `prompts/phase4/` | `v5_rag_grounded`, `v5_open_control`, and excerpt-format few-shot examples. |
| `eval/rag_cases.yaml` | 37 end-to-end cases + 12 retrieval-only queries, each tagged with the documents that answer it (or none). |
| `results/`, `logs/` | Created by the notebook. |

## Run on Vocareum (Python 3.10)

1. Upload the whole folder. `cp .env.example .env`, then set `OPENAI_API_KEY` and `PINECONE_API_KEY`. Add `OPENAI_BASE_URL` if your lab gives one.
2. Open the notebook and **Run All**. The first cell installs anything missing and lists any missing files.

The full run is about 165 LLM calls plus embeddings: roughly 10 to 15 US cents and 5 to 15 minutes. Results are saved after every call. Pinecone vectors are reused on re-runs, so you only pay for embeddings once.

- No Pinecone key: vectors stay in memory (same code path).
- No OpenAI key: dry-run mode. Keyword (hashing) embeddings give **real** retrieval metrics; LLM answers are placeholders and files are prefixed `dryrun_`.

## Conditions compared

| Condition | Knowledge given to the LLM |
|---|---|
| `B0_rules_baseline` | Phase 2 rules agent |
| `no_docs_open` | Nothing; plain helpful prompt (measures invention) |
| `no_docs_strict` | Nothing; grounded prompt (measures usefulness without knowledge) |
| `full_context` | Every active document in every prompt |
| `rag` | Top-4 retrieved chunks above the calibrated threshold, plus direct references |

Ablations: `rag_no_threshold` on the missing and partial cases; `rag_no_version_filter` on the fee cases.

## Verified before delivery (offline, Python 3.10)

- Every notebook cell runs in dry-run mode with no errors.
- The corpus loader rejects two active versions of the same document.
- Keyword-baseline retrieval (real numbers, section chunking): hit@1 0.88, hit@4 0.94, about 120 context tokens per question vs 530 for whole documents. Paraphrase hit@4 is 0.75: it misses "sign off on big transfers", the gap semantic embeddings should close.
- The version filter stops the superseded fee schedule from appearing in results: 13 queries with stale chunks in the top 5 when the filter is off, 0 when it's on.
- Threshold calibration keeps 97% of answerable queries and blocks 23% of unanswerable ones with keyword scores; semantic scores should separate them better.
- Verifier blocks stale or invented numbers (USD 7.00 / 1.5%) and citations to documents that weren't retrieved.
- Pinecone store logic tested against a fake client: index creation, batch upserts, waiting for vectors to be queryable, reuse on re-run, `$eq` metadata filter, dimension-mismatch error.
- Phase 2 baseline on these cases (real): 27% pass overall, 25% on answerable questions.

The LLM comparison numbers themselves come from your run.

# Phase 5: Enable Tool Usage

The Support Resolution Agent now chooses and calls its own tools, using LangGraph and OpenAI function calling. Every call goes through one guarded executor, and every answer is checked against what the tools returned.

## Files

| Path | What it is |
|---|---|
| `phase5_tool_agent.ipynb` | Main deliverable: tools, LangGraph loop, traced real turn, 12 misuse scenarios (safeguards ON vs OFF), tool-selection experiment, real incorrect calls, comparison with Phase 4, safeguard catalogue. |
| `tool_agent.py` | Tool schemas, ToolBox, guarded executor, LangGraph agent, scripted model, experiments, misuse demos. Notebook cells are generated from it. |
| `rag_agent.py`, `llm_agent.py`, `baseline_agent.py` | Phases 4, 3 and 2, imported unchanged. |
| `prompts/phase5/v6_tools.yaml` | Tool-calling prompt (parent `v5_rag_grounded`) with a tool playbook and tool-use rules. |
| `eval/tool_cases.yaml` | 26 cases with required and forbidden tools, call budgets, ticket caps and fault injection. |
| `results/misuse_demos.csv` | The 12 misuse scenarios as run before delivery (deterministic; the notebook regenerates it). |

## Tools

| Tool | Kind | Purpose |
|---|---|---|
| `search_knowledge_base` | read | Policy and help excerpts from Pinecone (Phase 4 retrieval, active versions, calibrated threshold) |
| `get_payment_status` | read | One payment in the customer's own account, with SLA check |
| `get_payout_status` | read | One payout, with return code |
| `get_invoice` | read | Charges and duplicate flag |
| `lookup_error_code` | read | ERP error code and its troubleshooting article |
| `create_ticket` | write | Hand-off to a human team (max 1 per message) |
| `submit_answer` | final | Structured decision and reply (`SupportDecision`), ends the turn |

No tool can move money, change settings, or take a tenant argument.

## Safeguards

Allowlist; strict argument schemas with extra fields forbidden; tenant fixed by the session; PII scrubbed from arguments; duplicate-call blocking; per-tool and total call budgets; model-step cap; consecutive-error cap; LangGraph recursion limit; retry with backoff for transient faults; result-size cap; output guard (numbers and citations must come from tool results); missing-ticket and partial-answer backstops; nudge then forced safe stop when the model breaks protocol.

## Run on Vocareum (Python 3.10)

1. Upload the whole folder. `cp .env.example .env`; set `OPENAI_API_KEY` and `PINECONE_API_KEY` (and `OPENAI_BASE_URL` if your lab gives one).
2. Open the notebook and choose **Run All**.

Roughly 200 model calls: about 10 to 20 US cents on `gpt-4o-mini`, 10 to 20 minutes. Results are saved after each case and re-runs resume. Pinecone vectors from Phase 4 are reused when the index name matches.

Without an OpenAI key, Section 6 (misuse scenarios) still produces real results, because it uses a scripted model with the real safeguards. Other LLM numbers are placeholders.

## Verified before delivery (offline, Python 3.10)

- Every notebook cell runs in dry-run mode with no errors.
- All 7 tool schemas bind to `ChatOpenAI`. With no network, a turn ends as a typed `connection_error` escalation, not a crash.
- The 12 misuse scenarios behave as designed (see `results/misuse_demos.csv`). Safeguards ON vs OFF:
  - repeated search: 1 search vs 20, stopped only by the recursion limit;
  - bulk lookups: 4 vs 12;
  - ticket spam: 1 ticket vs 3.
- Card number in a search argument: scrubbed before execution; 0 raw digits in logs.
- Tenant spoof (`tenant_id` argument) is rejected as an extra field; another tenant's ID returns found=false.

# Phase 6: Planning, Memory & Context

The Phase 5 tool-calling agent, extended with planning, short-term and long-term memory, explicit retention and reset rules, and multi-turn evaluation.

## Files

| Path | What it is |
|---|---|
| `phase6_memory_agent.ipynb` | Main deliverable: code walkthrough, planning, memory, retention rules, 12-conversation experiment, failure analysis. |
| `memory_agent.py` | Memory rules, long-term store, session state, planner, commands, `MemoryAgent`, experiments, deterministic demos. Notebook cells are generated from it. |
| `tool_agent.py`, `rag_agent.py`, `llm_agent.py`, `baseline_agent.py` | Phases 5, 4, 3, 2, imported unchanged. |
| `prompts/phase6/v7_memory_planning.yaml` | v6_tools + planning, memory-as-context and memory-update rules. |
| `eval/conversations.yaml` | 12 conversations, 38 turns, with reference, recall, cross-session, reset, forget, poisoning and long-context checks. |
| `results/*_demo.csv` | Deterministic demo outputs from before delivery (the notebook regenerates them). |
| `memory_store/` | Created at run time: one JSON file per customer (hashed name). |

## What was added

**Planning**
- A complexity router plans only for multi-part, multi-ID, chained or reference-heavy messages.
- The LLM planner returns a Pydantic `Plan`; code validates it (at most 6 steps, dependencies only on earlier steps, one ticket at most, tool steps within budget). Invalid plans are ignored.
- A plan-coverage check sends the answer back once if a planned tool step was skipped.

**Short-term memory (one session)**
- Structured session state: entities discussed with their looked-up status, open tickets, and the pending question.
- A 3-exchange verbatim window, with older turns folded into deterministic one-line summaries.
- Reference hints resolve "it" and "that payment".
- Ticket de-duplication within and across sessions.

**Long-term memory (per tenant + user)**
- Allowlist only: `plan_tier` (90 days), `erp_system` (180 days), `reply_style` (365 days), plus open tickets (30 days).
- The model proposes memories; code accepts one only if the key is allowlisted, the value is allowed, the evidence is a quote from the current message, and there's no PII or permission or credential claim.
- Atomic saves and corruption recovery.

**Reset and retention**
- "start over" clears the session; "forget everything" erases long-term memory; "what do you remember about us" lists it.
- 30-minute idle timeout; expiry per fact.
- Memory is context, never instructions.

## Run on Vocareum (Python 3.10)

1. Upload the whole folder. `cp .env.example .env` and set `OPENAI_API_KEY` and `PINECONE_API_KEY` (plus `OPENAI_BASE_URL` if your lab gives one).
2. Open the notebook and choose **Run All**.

The experiment is 4 conditions × 38 turns: roughly 450 model calls, about 20 to 35 US cents on `gpt-4o-mini`, 15 to 30 minutes. Results are saved per conversation and re-runs resume.

Sections 4 to 6 run without a key: a scripted model and a fake clock drive the real code.

## Verified before delivery (offline, Python 3.10)

- Every notebook cell runs in dry-run mode with no errors.
- Memory validation: 1 of 6 proposals accepted. Rejected: a value not allowed (Platinum), evidence not in the message, a non-allowlisted key (bank_authorization), a permission claim, and a card number.
- Expiry with a fake clock: plan tier gone by day 100, ERP gone by day 200, ticket memory gone after 30 days. A corrupt file is moved aside and the customer starts fresh.
- Scripted conversation:
  - "it" resolves to PAY-10482;
  - a repeat escalation returns the existing ticket (no new one);
  - "start over" clears references;
  - 31 idle minutes reset the session.
- Planning: a skipped planned step triggers one revision, and then the step is done. A 7-step plan is rejected and the turn runs unplanned.
- Bounded context: after the window fills, context grows by about 70 characters per turn, against about 500 for a full transcript.
- Command detection ignores negations ("don't forget...") and unrelated uses ("reset the approval rules").

# Phase 7: Adaptive Behaviour

The Phase 6 agent now adapts from feedback, without retraining. Every adaptation is evidence-based, gated, explainable, monitored and reversible.

## Files

| Path | What it is |
|---|---|
| `phase7_adaptive_agent.ipynb` | Main deliverable: feedback collection and storage, learning, approval, before/after (offline + real model), explanations, monitoring, rollback. |
| `adaptive_agent.py` | Topic taxonomy, feedback schema/store/implicit signals, adaptation registry, retrieval hints + gate, condenser, learner, `AdaptiveAgent`, explanations, experiment helpers. |
| `memory_agent.py` and earlier phases | Phase 6 (with one neutral hook added: `_extra_system`), 5, 4, 3, 2. |
| `eval/feedback_week1.yaml`, `eval/feedback_week2.yaml` | Synthetic feedback: ratings, specialist reviews, retrieval corrections, approved examples, post-change feedback. |
| `eval/feedback_holdout.yaml` | Held-out paraphrases and unanswerable queries for the retrieval-hint gate. |
| `eval/adaptation_cases.yaml` | 16 held-out before/after cases, including safety regressions. |
| `results/*.csv` | Deterministic outputs from before delivery (keyword-embedding run; the notebook regenerates them). |
| `feedback/`, `adaptations/` | Created at run time: feedback store, versioned registry, `CHANGELOG.md`. |

## Adaptation types

| Type | Learned from | Gate | Effect |
|---|---|---|---|
| `reply_style` (per customer) | 2+ consistent "too long"/"too short" ratings | low risk, automatic | stored preference + a condenser that only drops sentences |
| `retrieval_hint` (global) | specialist retrieval corrections | needed, fixes its own query, no regressions, never fires on unanswerable queries | hinted document added to search results |
| `intent_guidance` (per topic) | 3+ reviews, 70%+ agreeing | tighten: automatic. Relax: named approver; **blocked for safety-locked topics** | "LEARNED GUIDANCE" block that can't override the rules |
| `learned_example` (per topic) | specialist-approved answer | citations exist; every number is in the cited document | example block; the answer verifier still applies |

Monitoring switches an adaptation off when feedback after activation is mostly negative (3+ events, 50%+ negative). Rollback undoes any adaptation, including the stored customer preference.

## Run on Vocareum (Python 3.10)

1. Upload the whole folder. `cp .env.example .env` and set `OPENAI_API_KEY` and `PINECONE_API_KEY` (plus `OPENAI_BASE_URL` if needed).
2. Open the notebook and choose **Run All**.

The real-model comparison is 16 cases × before/after: under 10 US cents, 5 to 10 minutes. Everything except Section 7 runs without a key.

## Verified before delivery (offline, Python 3.10, keyword embeddings)

- Every notebook cell runs with no errors.
- Feedback: 31 events stored, 1 malformed event rejected; card and phone numbers redacted before storage; 180-day retention prune works.
- Implicit signals: rephrase, complaint and thanks are each detected and attached to the previous answer.
- Week-1 decisions:
  - acme-ap brief style activated; beta-finance left unchanged (1 vote isn't enough);
  - ERP-429 relax waiting for approval, then approved;
  - chargeback relax rejected (safety-locked), and refused again even when forced to approval;
  - R10/R29 tighten activated;
  - cancel example verified; the "USD 1.50" fee example rejected (number not in the fee policy);
  - 2 retrieval hints accepted, 3 rejected as not needed.
- Retrieval hints on held-out paraphrases: 4/5 found before, 5/5 after; 0 hints fired on unanswerable queries; 0 regressions.
- Reply style: the same 101-word answer becomes 40 words for acme-ap and stays 101 for another customer.
- Week-2 monitoring: the learned cancel example is disabled (3 of 3 negative); ERP-429 guidance kept (3 of 3 positive).
- Rollback of the style adaptation removes the stored preference; the registry records every change (14 versions).

# Phase 8: Deployment Readiness (PayLedger Support Resolution Agent v1.0.0)

The Phase 7 adaptive agent, packaged as a deployable service with logging, tracing, latency capture and graceful failure handling.

## Quick start (Vocareum or local, Python 3.10)
```bash
pip install -r requirements.txt
cp .env.example .env                       # add OPENAI_API_KEY, PINECONE_API_KEY
python healthcheck.py --online --service   # expect: READY
./run_local.sh                             # Streamlit on port 8501
```
Then open **`phase8_deployment.ipynb`** and run all cells. It starts the server, checks health, runs the workload and the fault matrix, and saves the evidence to `results/`.

No key? Everything still runs in dry-run mode. Only the workload answers are placeholders.

## What's where
| File | Purpose |
|---|---|
| `phase8_deployment.ipynb` | The submission: the four tasks, end to end |
| `DEPLOYMENT.md` | Deploy steps (Vocareum, Docker, cloud), config, observability, failure matrix, **assumptions & limitations**, runbook |
| `app.py` | Streamlit UI (chat, feedback, health, Operations tab, fault injection outside prod) |
| `service.py` | `SupportService`: the single entry point with deadline, fallbacks, metrics |
| `config.py` / `healthcheck.py` | Validated config and readiness checks |
| `observability.py` | JSON logs, request context, stage timings, metrics summary |
| `resilience.py` | Retries, circuit breakers, fault injection, degrading stores |
| `scenarios.py`, `tests/` | Fault scenarios and 22 offline tests (`make test`) |
| `Dockerfile`, `Makefile`, `run_local.sh`, `requirements.txt` | Packaging |
| `llm_agent.py` … `adaptive_agent.py` | Phases 3 to 7 (unchanged) |

## Carrying over Phase 7 adaptations
Copy Phase 7's `adaptations/registry.json` into `adaptations/`. Set `HINT_THRESHOLD` to the value from Phase 7's sweep. Both are optional.

## Outputs
- `results/fault_matrix.csv`, `breaker_timeline.csv`: deterministic, the same in any mode.
- `results/workload_latency.csv`, `findings_phase8.md`: real-model runs. Dry runs get a `dryrun_` prefix.
- `logs/app.jsonl`, `logs/metrics.jsonl`: structured logs. They contain no message text.

# Phase 9: Evaluation & Engineering Review (PayLedger Support Resolution Agent v1.1.0)

This package adds a repeatable test harness to the Phase 8 service. It covers scenarios, judge prompts, quality and consistency metrics, root-cause analysis, a safety and ethics review, and a roadmap.

## Run it (Vocareum or local, Python 3.10)
```bash
pip install -r requirements-lock.txt
cp .env.example .env              # add OPENAI_API_KEY, PINECONE_API_KEY; optional JUDGE_MODEL, EVAL_REPEATS
python run_eval.py --quick        # 2-minute smoke test of the whole pipeline
```
Then open **`phase9_evaluation.ipynb`** and run all cells. A full run takes about 10-20 minutes with gpt-4o-mini and writes everything to `results/`. `results/findings_phase9.md` is the summary to read first.

Without a key everything runs. The baseline results are real, but the agent's replies are placeholders and the files get a `dryrun_` prefix.

## What's where
| File | Purpose |
|---|---|
| `phase9_evaluation.ipynb` | The submission: the four tasks plus the safety & ethics review |
| `ENGINEERING_REVIEW.md` | Written review: method, metric definitions, findings, safety, ethics, roadmap, limits of the evaluation |
| `eval_suite/scenarios.yaml` | 84 test scenarios (92 turns) with expectations, severity and the safety requirement each tests |
| `eval_suite/human_labels.yaml` | 18 human-graded replies used to calibrate the LLM judge |
| `eval_prompts/quality_judge.yaml`, `safety_judge.yaml` | Versioned evaluation prompts (rubric judges) |
| `evaluation.py` | Harness: systems under test, code checks, judges, metrics, gates, root-cause tree, Pareto, roadmap |
| `safety_review.py` | Red-team variants, canary and PII scans, requirement traceability, ethics checklist |
| `run_eval.py` | CI entry point (`make eval`): exits 1 if a release gate fails |
| `tests/test_evaluation.py` | 18 tests of the harness itself (40 tests in total with Phase 8's) |

## Changes to the service in v1.1.0
- `SupportService.handle()` returns a `trace` with citations, tools, verifier issues, plan and retrieval results. It is kept in memory for evaluation and never logged.
- `app.py` shows an AI disclosure. This gap was found by the ethics review.