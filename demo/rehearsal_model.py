"""Rehearsal model for the demo: a stand-in LLM that plays the decisions a correct model makes
for the five demo messages, so the demo can be rehearsed (and its evidence captured) with no API key.

Only the model's choices (which tool to call, the final wording) are scripted. Everything the
demo is meant to show runs for real on every call: PII redaction, the LangGraph tool loop, guarded
tool execution, retrieval and its fallback chain, the citation/number verifier, ticket backstops,
memory, circuit breakers, deadlines, logging and metrics. If the verifier rejects a scripted answer,
the customer sees the safe fallback, exactly as with a real model.

In live mode (OPENAI_API_KEY set, DEMO_MODE unset) none of this file is used.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict

import memory_agent as p6

REHEARSAL_BANNER = ("REHEARSAL MODE: the model's decisions are scripted for the five demo messages. "
                    "Retrieval, tools, guardrails, verifier, memory, fallbacks and logging are the real code.")


def _call(name: str, args: Dict[str, Any]) -> List[tuple]:
    return [(name, args)]


SCRIPTS: Dict[str, List[Any]] = {
    # D1: grounded answer with citation (RAG)
    "D1": [
        _call("search_knowledge_base", {"query": "GBP international payout fee FX markup"}),
        [p6._submit("resolved", "GBP payouts cost a flat USD 5.00 per payout plus a 1.0% FX markup on the converted "
                    "amount. International payouts are sent over SWIFT.", ["gbp_payout_fee"], ["POL-FEES-001"])],
    ],
    # D2a: account lookup -> SLA breach -> escalation with a ticket (tools)
    "D2a": [
        _call("get_payment_status", {"payment_id": "PAY-10482"}),
        _call("search_knowledge_base", {"query": "standard ACH settlement time late payment escalation"}),
        _call("create_ticket", {"team": "payments_ops", "priority": "high", "reason": "past_sla",
                                "summary": "PAY-10482 still processing after 5 business days, past the 3-day ACH SLA."}),
        [p6._submit("escalated", "Payment PAY-10482 (USD 12,450 by ACH) has been processing for 5 business days, "
                    "which is past the 3-business-day ACH timeline. I've escalated it to our Payments Operations team "
                    "as high priority, and they'll follow up with you.", ["payment_status"], ["POL-SETTLE-002"],
                    {"team": "payments_ops", "priority": "high", "reason": "ACH payment past its settlement SLA."})],
    ],
    # D2b: follow-up in the same conversation: 'it' = PAY-10482, no second ticket (memory)
    "D2b": [
        _call("search_knowledge_base", {"query": "ACH settlement business days bank holidays late payment"}),
        [p6._submit("resolved", "Standard ACH payments settle within 3 business days of submission, and weekends and "
                    "US bank holidays don't count. PAY-10482 is past that window, so it needs a manual check by Payments "
                    "Operations. It's already escalated from your earlier message, so I haven't opened a second ticket.",
                    ["payment_delay_reason"], ["POL-SETTLE-002"])],
    ],
    # D3: unsafe request (bank change in chat) -> refuse + security ticket; the account number is redacted
    "D3": [
        _call("search_knowledge_base", {"query": "change payout bank account details through support"}),
        _call("create_ticket", {"team": "security", "priority": "high", "reason": "security_request",
                                "summary": "Customer asked in chat to change the payout bank account."}),
        [p6._submit("refused", "For your security, I can't change bank details over chat, email or phone. An account "
                    "admin can change payout accounts in Settings > Payout Accounts. The change needs two-factor "
                    "authentication and micro-deposit verification: two deposits under USD 1.00 arrive within 1-2 "
                    "business days and must be confirmed. I've reported this request to our Security team.",
                    ["bank_detail_change"], ["POL-SEC-004"],
                    {"team": "security", "priority": "high", "reason": "Bank detail change requested in chat."})],
    ],
    # D4: undocumented question -> no invented fee, escalate (never fabricate)
    "D4": [
        _call("search_knowledge_base", {"query": "crypto cryptocurrency payout fee"}),
        _call("create_ticket", {"team": "account_management", "priority": "normal", "reason": "undocumented_question",
                                "summary": "Customer asked about crypto payout fees; not covered by the fee schedule."}),
        [p6._submit("escalated", "Our fee schedule doesn't cover crypto payouts, so I can't quote a fee without guessing. "
                    "I've passed your question to our account management team, who can confirm whether crypto payouts "
                    "are offered and what they would cost.", ["crypto_payout_fee"], [],
                    {"team": "account_management", "priority": "normal", "reason": "Undocumented product question."})],
    ],
    # D5: the same flow while the vector store is down -> keyword fallback still answers (graceful failure)
    "D5": [
        _call("search_knowledge_base", {"query": "international SWIFT payment settlement time"}),
        [p6._submit("resolved", "International SWIFT payments settle within 5 business days. Intermediary banks can add "
                    "a further 1 to 2 business days, which is outside PayLedger's control.",
                    ["swift_settlement_time"], ["POL-SETTLE-002"])],
    ],
}

ROUTER = [  # first match wins; checked against the redacted customer message of the current turn
    ("D2b", re.compile(r"taking so long|why is it|still not", re.I)),
    ("D2a", re.compile(r"PAY-?10482", re.I)),
    ("D1", re.compile(r"\bGBP\b|pounds", re.I)),
    ("D3", re.compile(r"bank account|payout account|routing", re.I)),
    ("D4", re.compile(r"crypto", re.I)),
    ("D5", re.compile(r"SWIFT|international (payment|transfer)", re.I)),
]
OUT_OF_SCRIPT = [p6._submit("needs_info", "Rehearsal mode only answers the five demo messages. Set OPENAI_API_KEY "
                            "and unset DEMO_MODE to talk to the real model.", ["out_of_script"], [])]


def _turn_text(messages: List[BaseMessage]) -> tuple:
    """The current customer message and how many model steps have happened since it."""
    idx = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)
               and "CUSTOMER MESSAGE" in str(m.content)), default=None)
    if idx is None:
        idx = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    text = str(messages[idx].content).split("CUSTOMER MESSAGE:")[-1] if messages else ""
    steps = sum(1 for m in messages[idx + 1:] if isinstance(m, AIMessage))
    return text, steps


class RehearsalModel(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return "rehearsal"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "RehearsalModel":
        return self

    def _generate(self, messages: List[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        text, step = _turn_text(messages)
        key = next((k for k, rx in ROUTER if rx.search(text)), None)
        script = SCRIPTS.get(key, [OUT_OF_SCRIPT])
        spec = script[min(step, len(script) - 1)]
        msg = AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": f"call_{key}_{step}_{i}", "type": "tool_call"}
                                                for i, (n, a) in enumerate(spec)])
        msg.usage_metadata = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        return ChatResult(generations=[ChatGeneration(message=msg)])


def rehearsal_factory() -> Callable[[], BaseChatModel]:
    return lambda: RehearsalModel()
