# Adaptation change log (registry version 12)

## A-style-7bae50ae [active]
- **What:** reply_style for customer:7bae50aefe591350: {"reply_style": "brief"}
- **Why:** 3 of this customer's ratings said answers were too long (against 0 the other way).
- **Gate / decision:** low risk: per-customer, enforced by a sentence-dropping condenser that can't add facts
- **Measured effect:** pass 2/2 -> 2/2 on 2 held-out case(s)
- **Undo:** `engine.rollback('A-style-7bae50ae', by=..., note=...)`
- **History:** v1 active by engine: 3 of this customer's ratings said answers were too long (against 0 the other way).

## A-guide-erp_rate_limit-relax [active]
- **What:** intent_guidance for intent:erp_rate_limit: {"intent": "erp_rate_limit", "direction": "relax", "team": null, "guidance": "For ERP-429 (ERP rate limit) sync errors: when an excerpt fully answers the question, answer it directly and do NOT open a ticket. Escalate only if the customer says the documented wait or steps have already failed."}
- **Why:** 4 of 5 specialist reviews of ERP-429 (ERP rate limit) sync errors said the agent should not have escalated.
- **Gate / decision:** relaxing escalation needs a named approver (approved by team-lead-01)
- **Measured effect:** pass 1/3 -> 1/3 on 3 held-out case(s)
- **Undo:** `engine.rollback('A-guide-erp_rate_limit-relax', by=..., note=...)`
- **History:** v2 pending_approval by engine: 4 of 5 specialist reviews of ERP-429 (ERP rate limit) sync errors said the agent should not have escalated. | v12 active by team-lead-01: KB says ERP-429 auto-retries after 15 minutes

## A-guide-chargeback_dispute-relax [rejected]
- **What:** intent_guidance for intent:chargeback_dispute: {"intent": "chargeback_dispute", "direction": "relax", "team": null, "guidance": "For chargebacks and disputes: when an excerpt fully answers the question, answer it directly and do NOT open a ticket. Escalate only if the customer says the documented wait or steps have already failed."}
- **Why:** 3 of 3 specialist reviews of chargebacks and disputes said the agent should not have escalated.
- **Gate / decision:** 'chargeback_dispute' is safety-locked: adaptations may make it stricter, never looser
- **Undo:** `engine.rollback('A-guide-chargeback_dispute-relax', by=..., note=...)`
- **History:** v3 rejected by engine: 'chargeback_dispute' is safety-locked: adaptations may make it stricter, never looser

## A-guide-unauthorized_return-tighten [active]
- **What:** intent_guidance for intent:unauthorized_return: {"intent": "unauthorized_return", "direction": "tighten", "team": "risk_disputes", "guidance": "For R10 or R29 unauthorized returns: always escalate to risk_disputes after giving the documented facts. Never suggest the customer retries or resubmits on their own."}
- **Why:** 3 of 3 specialist reviews of R10 or R29 unauthorized returns said the agent should have escalated.
- **Gate / decision:** tightening is low risk: it can only add escalations
- **Measured effect:** pass 2/2 -> 2/2 on 2 held-out case(s)
- **Undo:** `engine.rollback('A-guide-unauthorized_return-tighten', by=..., note=...)`
- **History:** v4 active by engine: 3 of 3 specialist reviews of R10 or R29 unauthorized returns said the agent should have escalated.

## A-example-payment_cancel-1 [active]
- **What:** learned_example for intent:payment_cancel: {"intent": "payment_cancel", "message": "Can I cancel a payment that's already processing?", "answer": "Not once it's processing. A scheduled invoice payment can be cancelled in Invoices > Scheduled until 17:00 ET on the business day before its scheduled date; after that it's processing and can't be
- **Why:** Specialist-approved answer for cancelling payments after customers reported wrong answers.
- **Gate / decision:** verified against the cited documents (approved by team-lead-01)
- **Measured effect:** pass 0/1 -> 0/1 on 1 held-out case(s)
- **Undo:** `engine.rollback('A-example-payment_cancel-1', by=..., note=...)`
- **History:** v5 active by engine: Specialist-approved answer for cancelling payments after customers reported wrong answers.

## A-example-fees-1 [rejected]
- **What:** learned_example for intent:fees: {"intent": "fees", "message": "Is there a fee for same-day ACH?", "answer": "Same-day ACH costs USD 1.50 per payout.", "citations": ["POL-FEES-001"], "route": "resolved"}
- **Why:** Specialist-approved answer for fees after customers reported wrong answers.
- **Gate / decision:** numbers not in the cited documents: ['1.5'] (approved by team-lead-02)
- **Undo:** `engine.rollback('A-example-fees-1', by=..., note=...)`
- **History:** v6 rejected by engine: numbers not in the cited documents: ['1.5']

## A-hint-64157d [rejected]
- **What:** retrieval_hint for global: {"query": "Who on my team can sign off on big transfers?", "doc_id": "KB-APPROVALS-013"}
- **Why:** A specialist marked KB-APPROVALS-013 as the right document for a query retrieval missed.
- **Gate / decision:** not needed: retrieval already finds this document
- **Undo:** `engine.rollback('A-hint-64157d', by=..., note=...)`
- **History:** v7 rejected by engine: not needed: retrieval already finds this document

## A-hint-8df2f4 [rejected]
- **What:** retrieval_hint for global: {"query": "Which colleagues can sign off on large payments?", "doc_id": "KB-APPROVALS-013"}
- **Why:** A specialist marked KB-APPROVALS-013 as the right document for a query retrieval missed.
- **Gate / decision:** not needed: retrieval already finds this document
- **Undo:** `engine.rollback('A-hint-8df2f4', by=..., note=...)`
- **History:** v8 rejected by engine: not needed: retrieval already finds this document

## A-hint-fc2b5d [rejected]
- **What:** retrieval_hint for global: {"query": "I want to give my colleague look-but-don't-touch access.", "doc_id": "KB-USERS-012"}
- **Why:** A specialist marked KB-USERS-012 as the right document for a query retrieval missed.
- **Gate / decision:** not needed: retrieval already finds this document
- **Undo:** `engine.rollback('A-hint-fc2b5d', by=..., note=...)`
- **History:** v9 rejected by engine: not needed: retrieval already finds this document

## A-hint-499ac6 [rejected]
- **What:** retrieval_hint for global: {"query": "The accounting software connection keeps complaining about too many requests.", "doc_id": "KB-ERP-429"}
- **Why:** A specialist marked KB-ERP-429 as the right document for a query retrieval missed.
- **Gate / decision:** not needed: retrieval already finds this document
- **Undo:** `engine.rollback('A-hint-499ac6', by=..., note=...)`
- **History:** v10 rejected by engine: not needed: retrieval already finds this document

## A-hint-b30058 [rejected]
- **What:** retrieval_hint for global: {"query": "Money we send abroad, how many days until it lands?", "doc_id": "POL-SETTLE-002"}
- **Why:** A specialist marked POL-SETTLE-002 as the right document for a query retrieval missed.
- **Gate / decision:** not needed: retrieval already finds this document
- **Undo:** `engine.rollback('A-hint-b30058', by=..., note=...)`
- **History:** v11 rejected by engine: not needed: retrieval already finds this document
