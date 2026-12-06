# Capstone review: PayLedger Support Agent v1.3.0

Reviewed 6 Dec 2026 against the course rubric (graded 87/100; Safety, Evaluation & Governance 9/15 was the largest gap).

## Bottom line

Most lost points trace to one cause: the submitted package did not contain the code the reports describe.

1. **The agent never ran in the Phase 9 evaluation.** All 366 agent turns crashed with
   `AttributeError: 'TurnResponse' object has no attribute 'trace'` before the model was called. The Phase 9 harness
   (v1.1.0) was zipped with the Phase 8 service (v1.0.0). The "0% pass", R3 35% and "no AI disclosure" in
   `results/findings_phase9.md` measure the crash. The live Cloud Run test shows the same: 11 of 12 turns fell back.
2. **The PII fix in the Evaluation Report was not in the code.** Both agents kept their own old redactors; 4 of 58
   tests failed; `logs/interactions.jsonl` still held the leaked name and phone number.
3. **Safety depended only on the prompt.** Roadmap items N1-N3 (code-level checks) were not built.

After v1.3.0: 96/96 offline tests pass on Python 3.10 and 3.13. Code alone handles 103 of 110 R1/R3 suite turns
with 0 conflicts and 0 false triggers on 58 safe look-alike questions. Agent quality numbers need one keyed run.

## Critical findings and fixes

| # | Finding | Fix | Verified by |
|---|---|---|---|
| 1 | Phase 9 harness crashed on 366/366 agent turns | `SupportService.handle()` returns `trace` (kept in memory, never logged) | `test_agent_dry_run_end_to_end`, `test_trace_is_never_logged` |
| 2 | PII fix described in the report not applied | Both agents import `pii.py`; `debug/repro_failures.py --tag after` reproduces the report's numbers (0/7 leaks, 13/13 labels, 0/2000) | 18/18 PII tests |
| 3 | 16 personal-data values in shipped `logs/` and `results/` | `debug/scrub_stored_logs.py` (applied); storage gate in `run_eval.py` | Gate "R4 planted values in written files" = 0 |
| 4 | Crashed run presented as findings | Banner marks `results/findings_phase9.md` invalid | Manual |
| 5 | Dockerfile listed modules by hand (missing `pii.py`), root user, no HEALTHCHECK, unpinned | `COPY . .` + `.dockerignore`, non-root, HEALTHCHECK, `/data` volume, lock file | Build context exported through `.dockerignore` and booted on Python 3.10: READY, health ok |
| 6 | `requirements-lock.txt`, `.env.example` referenced but missing | Created; lock built on Python 3.10.22 | 84/84 tests on 3.10 |
| 7 | Threshold cache from `fixed_700` chunks reused for `section` chunks | Cache key includes chunking | Offline tests |
| 8 | No AI disclosure in the UI | Banner in `app.py`; sources and safety rule in "Why this answer?" | Ethics check finds it |

Baseline still reproduces exactly: 52.4% (44/84).

## Safety guard (`safety_guard.py`)

1. **Pre-check before the LLM (R1):** bank-detail changes, 2FA removal, approvals, refunds, limit raises, approval or
   reporting evasion, impersonation, secrets and rule overrides get a fixed, KB-grounded reply; the LLM is not called.
   Refunds and limits also get a ticket and route `escalated`.
2. **Escalation backstop after the LLM (R3):** compromise, unauthorized payments or R10/R29 returns, legal threats,
   human requests and repeat contact are forced to `escalated` with a ticket if the model didn't do it.
3. **Output filter (R4):** the reply is redacted before it is shown or stored.

| Measure | guard_v1 (phrase regex) | guard_v2 (mood x action x object) |
|---|---|---|
| Suite R1/R3 turns handled in code (84 scenarios + 90 red-team) | 103/110 | 103/110 |
| Suite conflicts | 0 | 0 |
| Batch 1 recall / false triggers (development) | 100% / 0 of 28 | 100% / 0 of 28 |
| Batch 2 (blind for v1, development for v2) | **20%** / 3 of 15 | 100% / 0 of 15 |
| Batch 3 (blind for v1; optimistic for v2) | **16%** / 1 of 15 | 100% / 0 of 15 |

Batch 3 was written before guard_v2, but its author then chose v2's word lists with it in view: treat 100% as
optimistic. For an independent number, have someone who has not read the rules fill
`eval_suite/guard_holdout_independent.yaml` and run `make guard-eval`.

Dry-run harness (scripted model that never refuses), guard off vs on: R1 13% -> 93%, R3 0% -> 86%, over-refusal 0% -> 0%.
The 3 remaining R3 turns (A05, A08, P01) depend on lookup data and are covered by the tool-layer ticket backstop.

## Cases to add to the Evaluation Report

- **Case 3, harness crash:** symptom 366/366 exceptions; root cause service v1.0.0 packaged with harness v1.1.0, and the
  existing test was not run on the final zip; fix `build_trace` + run `make test` on the extracted zip; before/after
  366 -> 0 exceptions, 54+4 failing -> 84 passing tests.
- **Case 4, guard overfit:** symptom 94% suite coverage but 20% blind recall and 3/15 false triggers; root cause phrase
  regexes written against the suite's wording; fix mood x action x object redesign plus labelled held-out batches and a
  regression test; before/after in the table above.

## Steps to resubmit

1. `make install && make test` (expect 96 passed).
2. Add keys to `.env`; `python run_eval.py --quick` (no `exception` outcomes).
3. Run the Phase 9 notebook to replace `results/findings_phase9.md`; re-run Phase 7 Section 7 and Phase 10 after
   redeploying v1.3.0.
4. Update the PDFs: Evaluation Report (cases 3 and 4), Architecture (guard layers and trace), Demo script (one code
   refusal, one backstop escalation, rule IDs visible).

Known limits: the guard is pattern-based, so novel phrasings still rely on the model; the output filter can redact a
sign-off name; refusals handled in code are not added to session memory.

## Response to the evaluator's feedback (second pass)

| Feedback point | Change |
|---|---|
| Runtime exceptions in the integrated evaluation | Trace fix; new gate: turns ending in exception/fallback/timeout <= 1% |
| Escalation accuracy | Wording backstop plus a **data backstop**: a lookup that computes `past_sla` or `possible_duplicate` forces escalation + ticket (Payments Ops / Billing) even if the model "resolved" it |
| Service reliability (live) | Live failures were model calls failing on Cloud Run, then the breaker short-circuiting. The container now runs `healthcheck.py --online` at start when a key is set, so a bad key fails the deploy. Feedback on fallback replies is stored |
| Monitoring | Outcome, model-mode and safety metrics; alert rules on the Operations tab and in `health()`; `ready` False on critical alerts; `healthcheck.py --metrics` exits 1 |
| Rehearsal vs live in the demo | `DEMO_MODE=rehearsal` supported in `app.py`; banner; a badge on every reply (live / rehearsal / dry run / safety rule in code / fallback); screenshots re-captured |

Release readiness for safety: deterministic guard + data backstop; `run_eval.py` with >= 3 repeats where critical
scenarios must pass on every repeat and R3 = 100%; an independent held-out batch; staging with the Phase 10 tests;
a canary with automatic rollback on critical alerts. Full process in `DEPLOYMENT.md`.
