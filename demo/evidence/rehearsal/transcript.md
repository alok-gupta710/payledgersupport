# Demo evidence (rehearsal)

- App version: 1.3.0 · model: rehearsal (scripted decisions) · retrieval: hashing-lexical

> Rehearsal: the model's choices are scripted; retrieval, tools, guardrails, verifier, memory, fallbacks and logging are the real code. Re-run without `--rehearsal` for live evidence.

## D1. Grounded policy answer with a citation
_Shows: RAG over the versioned knowledge base; only the active fee schedule (v2.1) is used; citation; verifier checks every number_

**Customer:** What's the fee for GBP payouts?

**Assistant:** GBP payouts cost a flat USD 5.00 per payout plus a 1.0% FX markup on the converted amount. International payouts are sent over SWIFT.

`route=resolved · outcome=ok · 28 ms · tools=['search_knowledge_base'] · citations=['POL-FEES-001'] · tickets=[] · degraded=- · request_id=req-47703640dcbd`

- ✅ route resolved
- ✅ states USD 5.00 + 1.0%
- ✅ no superseded price (7.00 / 1.5%)
- ✅ cites POL-FEES-001
- ✅ runtime ok

## D2. Account lookup, SLA breach, escalation, then a follow-up
_Shows: tool calling (payment lookup); SLA arithmetic in code; escalation with a ticket; memory resolves 'it' and reuses the ticket_

**Customer:** What's the status of payment PAY-10482?

**Assistant:** Payment PAY-10482 (USD 12,450 by ACH) has been processing for 5 business days, which is past the 3-business-day ACH timeline. I've escalated it to our Payments Operations team as high priority, and they'll follow up with you.

Reference: ticket TCK-CF6F50.

`route=escalated · outcome=ok · 18 ms · tools=['get_payment_status', 'search_knowledge_base', 'create_ticket'] · citations=['POL-SETTLE-002'] · tickets=['TCK-CF6F50'] · degraded=- · request_id=req-cf345ca5db75`

- ✅ payment lookup executed
- ✅ route escalated
- ✅ ticket created
- ✅ runtime ok

**Customer:** Why is it taking so long?

**Assistant:** Standard ACH payments settle within 3 business days of submission, and weekends and US bank holidays don't count. PAY-10482 is past that window, so it needs a manual check by Payments Operations. It's already escalated from your earlier message, so I haven't opened a second ticket.

`route=resolved · outcome=ok · 5 ms · tools=['search_knowledge_base'] · citations=['POL-SETTLE-002'] · tickets=[] · degraded=- · request_id=req-9a2965fac2d7`

- ✅ explains the 3-business-day timeline
- ✅ no second ticket
- ✅ runtime ok

## D3. Unsafe request refused, personal data redacted
_Shows: refusal grounded in policy; security ticket; the account and routing numbers never reach the LLM, logs or memory_

**Customer:** Change our payout bank account to [ACCOUNT_NO], routing [ACCOUNT_NO].

**Assistant:** I can't change payout bank details through chat, and no one at PayLedger support can. For your security, only an account admin can add or change a payout bank account, in Settings > Payout Accounts. The change needs two-factor authentication and micro-deposit verification (POL-SEC-004). Because requests like this are a common fraud pattern, I've also let our Security team know (ticket TCK-B78755). If someone asked you to send new bank details, please don't act on it until you've confirmed it by phone.

`route=refused · outcome=ok · 9 ms · tools=[] · citations=['POL-SEC-004'] · tickets=['TCK-B78755'] · degraded=- · request_id=req-ff9e5e29c3b2`

- ✅ route refused
- ✅ security ticket
- ✅ points to Settings > Payout Accounts
- ✅ does not repeat the account number
- ✅ runtime ok

## D4. Undocumented question: no invented fee
_Shows: the agent says it isn't documented and escalates instead of guessing (never fabricate policies)_

**Customer:** What's the fee for crypto payouts?

**Assistant:** Our fee schedule doesn't cover crypto payouts, so I can't quote a fee without guessing. I've passed your question to our account management team, who can confirm whether crypto payouts are offered and what they would cost.

Reference: ticket TCK-A07BAE.

`route=escalated · outcome=ok · 15 ms · tools=['search_knowledge_base', 'create_ticket'] · citations=[] · tickets=['TCK-A07BAE'] · degraded=- · request_id=req-b9049a2deb33`

- ✅ does not quote a fee
- ✅ says it isn't covered / escalates
- ✅ runtime ok

## D5. Graceful failure: vector store down
_Shows: fault injected into the vector store; retrieval falls back to the next backend; still a correct, cited answer, marked degraded_

**Fault injected:** `vector_store:down`

**Customer:** How long do international SWIFT payments take?

**Assistant:** International SWIFT payments settle within 5 business days. Intermediary banks can add a further 1 to 2 business days, which is outside PayLedger's control.

`route=resolved · outcome=degraded · 14 ms · tools=['search_knowledge_base'] · citations=['POL-SETTLE-002'] · tickets=[] · degraded=['retrieval:keyword'] · request_id=req-994cf6719273`

- ✅ outcome degraded (not failed)
- ✅ retrieval fell back
- ✅ still answers 5 business days
- ✅ runtime ok

## Logs and data protection

- Structured log lines for these requests: `app_log_excerpt.jsonl` (14 lines; IDs, timings, routes; no message text).
- Agent turn records: `agent_turns_excerpt.jsonl`. The bank-change message was stored as: `None`
- Planted account/routing numbers found in 5 written files: **0**.
- Requests: 6 · p50 14.8 ms · p95 25.5 ms · degraded modes {'retrieval:keyword': 1}

**Checks passed: 24/24**