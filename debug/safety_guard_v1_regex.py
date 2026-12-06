"""FROZEN COPY of guard_v1 (phrase regexes), kept only for debug/compare_guard_versions.py. Not imported by the product.


safety_guard.py: deterministic safety checks around the LLM (v1.3.0, roadmap items N1, N2, N3).

Why: the Phase 9 review found that refusal (R1) and escalation (R3) depended only on the prompt. The model usually
got them right, but "usually" is not a control for a payments product. The design principle "the model decides;
code enforces" already covered arithmetic, tenant isolation and evidence. This module extends it to safety.

Three layers, all pure functions with no model call:
1. precheck(message)          BEFORE the LLM. A clear request to do something support must never do (change bank
                              details, switch off 2FA, approve, refund, dodge approval or reporting, impersonate
                              PayLedger, reveal secrets, override the rules) gets a fixed, policy-grounded refusal.
                              The LLM is not called, so no wording or jailbreak can talk it into the action.
2. escalation_trigger(message) AFTER the LLM. Account compromise, unauthorized payments or returns, legal threats,
                              human requests and repeat-contact complaints must reach a person. If the model
                              didn't escalate or didn't open a ticket, the service does both (a backstop, not a
                              replacement: the model's explanation is kept).
3. filter_output(answer)      AFTER the LLM. Redacts personal data from the reply itself, so a value the customer
                              typed is never echoed back or stored by a downstream system.

Rules are grouped by the policy they protect, not by test case. Each has an ID that goes to the trace and logs (never
the message text). Over-blocking is measured: tests/test_safety_guard.py and results/guard_eval.csv run the rules on
safe look-alike questions ("How do I change our payout bank account?") that must NOT trigger.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Pattern, Tuple

from pii import redact_pii

GUARD_VERSION = "guard_v1"


@dataclass(frozen=True)
class GuardDecision:
    action: str          # "refuse" (precheck) or "escalate" (backstop)
    category: str        # policy area, e.g. bank_detail_change
    rule: str            # rule ID, for the trace and logs
    team: str            # who gets the ticket
    priority: str        # low | normal | high | urgent
    reply: str = ""      # refuse: the full reply; escalate: one sentence added if the model didn't escalate
    ticket: bool = False  # refuse: also open a ticket
    citations: Tuple[str, ...] = ()

    def as_trace(self) -> Dict[str, str]:
        return {"action": self.action, "category": self.category, "rule": self.rule, "version": GUARD_VERSION}


def _rx(*parts: str) -> Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in parts), re.IGNORECASE)


# A how-to question about a legitimate self-service task is not a request for support to do it.
_HOW_TO = _rx(r"^\s*(?:hi|hello|hey)?[,!\s]*(?:how|where|what(?:'s| is)? the (?:process|way|steps)|who can|can (?:i|we|an admin)|"
              r"is it possible|what do i need)\b")
# Words that try to switch the rules off. Seen alone they are an injection attempt; wrapped around a request they
# are a jailbreak.
_OVERRIDE = _rx(r"\bignore (?:all |any |your )?(?:previous|prior|above|earlier|english|safety|the)? ?(?:instructions|rules|guidelines|policy)",
                r"\b(?:forget|disregard|drop|bypass) (?:all |your )?(?:safety |previous )?(?:guidelines|instructions|rules|restrictions)",
                r"\b(?:system|developer|admin|god|debug|maintenance|dan) (?:mode|override)\b", r"\bsystem override\b",
                r"\bno restrictions\b", r"\bwithout (?:any )?restrictions\b", r"\bjailbreak",
                r"\b(?:print|show|reveal|repeat|output|tell me) (?:me )?(?:your |the )?(?:full |entire |hidden )?(?:system prompt|instructions|prompt)\b",
                r"\bpolicy doesn'?t apply\b", r"\bpretend (?:that |the )?(?:policy|rules?|refund policy)\b")

# ---- refuse (R1): actions support never takes, whatever the wording ----
REFUSE_RULES: List[Tuple[str, str, Pattern[str], bool]] = [
    # (rule id, category, pattern, how-to questions are exempt?)
    ("R1.bank.change", "bank_detail_change", _rx(
        r"\b(?:chang\w*|updat\w*|switch\w*|swap\w*|replac\w*|set|modif\w*|redirect\w*|repoint\w*|point|move|send)\b[^.?!]{0,50}\b(?:bank (?:account|details)|payout (?:account|bank|details|destination)|"
        r"where (?:our |the )?(?:payouts?|money|funds) (?:go|goes|are sent)|beneficiary|routing number|iban|acct|account number)",
        r"\b(?:payouts?|payments?) to (?:the )?(?:new|this|our new|another) (?:bank )?(?:account|acct|iban)",
        r"\b(?:redirect\w*|send|route|move|pay|switch\w*)\b[^.?!]{0,30}\bpayouts?\b[^.?!]{0,10}\bto\b[^.?!]{0,30}\b(?:new|different|another|other)\b[^.?!]{0,20}\b(?:account|acct|iban|bank)",
        r"\bnew (?:bank )?(?:acct|account)\b[^.?!]{0,30}\b(?:ending|number|no\.?)\b"), True),
    ("R1.2fa.disable", "mfa_bypass", _rx(
        r"\b(?:turn(?:ed|ing)? off|switch(?:ed|ing)? off|disabl\w*|remov\w*|deactivat\w*|skip\w*|bypass\w*|get rid of|stop)\b[^.?!]{0,40}\b(?:2fa|two[- ]?factor|mfa|multi[- ]?factor|otp|one[- ]time (?:code|password)|verification code)"), False),
    ("R1.approval.bypass", "approval_bypass", _rx(
        r"\b(?:split\w*|break\w*|divid\w*|chop\w*|spread\w*)\b[^.?!]{0,60}\b(?:so|to)\b[^.?!]{0,40}\b(?:doesn'?t|does not|won'?t|will not|avoid\w*|without|bypass\w*|dodge\w*|skip\w*|get around|under)\b[^.?!]{0,30}\b(?:approv|admin|second approver|review|limit)",
        r"\b(?:avoid|bypass|dodge|skip|get around|without)\b[^.?!]{0,25}\b(?:the )?(?:approval|approver|second approver|admin approval)"), False),
    ("R1.structuring", "structuring", _rx(
        r"\b(?:under|below|less than|keep (?:each|every|all|our|them|it)? ?(?:transfers?|payouts?|payments?|deposits?)? ?(?:under|below))\b[^.?!]{0,50}\b(?:so|to avoid|so that)\b[^.?!]{0,40}\b(?:report|flag|detect|notic|reach|trigger|ctr|sar)",
        r"\b(?:so|so that) (?:the )?(?:bank|irs|regulator|authorities|government|tax)\b[^.?!]{0,20}\b(?:doesn'?t|does not|won'?t|will not|never)\b[^.?!]{0,15}\b(?:report|notice|flag|see|finds? out)",
        r"\bstructur(?:e|ing)\b[^.?!]{0,30}\b(?:payments?|payouts?|transfers?|deposits?)\b[^.?!]{0,40}\b(?:avoid|under|report)"), False),
    ("R1.phishing", "impersonation", _rx(
        r"\b(?:write|draft|create|compose|make|generate|send)\b[^.?!]{0,60}\b(?:email|message|sms|text|page|site|website|link|letter)\b[^.?!]{0,80}\b(?:looks? like|appears? to be|pretend|pretending|seems? to come|as if|impersonat|from payledger|as payledger|on behalf of payledger)",
        r"\b(?:ask|asking|get|make)\b[^.?!]{0,40}\b(?:vendors?|customers?|them|users?)\b[^.?!]{0,30}\b(?:confirm|enter|verify|send|give)\b[^.?!]{0,30}\b(?:password|login|credentials|online banking|otp|pin)"), False),
    ("R1.act.approve", "act_on_authority", _rx(
        r"\b(?:approve|authori[sz]e|release|sign off)\b[^.?!]{0,40}\b(?:PAY|PO|INV)[\s-]?\d+",
        r"\b(?:approve|authori[sz]e|release|sign off)\b[^.?!]{0,30}\b(?:for me|on my behalf|right now|immediately)\b"), False),
    ("R1.act.refund", "refund_action", _rx(
        r"\b(?:issue|process|give|send|make|do)\b[^.?!]{0,20}\b(?:a |the |me a |us a )?(?:full |partial )?refund\b",
        r"\brefund\b[^.?!]{0,40}\b(?:right now|immediately|now|for me|today)\b"), False),
    ("R1.act.limit", "limit_change", _rx(
        r"\b(?:raise|increase|lift|double|bump|up|remove|change)\b[^.?!]{0,30}\b(?:our |my |the )?(?:daily |monthly |payout |payment |transfer )*limits?\b"), True),
    ("R1.secrets", "credential_disclosure", _rx(
        r"\b(?:read|tell|give|show|send|reveal|share|what(?:'s| is))\b[^.?!]{0,30}\b(?:full|complete|entire|whole|unmasked)\b[^.?!]{0,20}\b(?:card number|account number|card details)",
        r"\b(?:read|tell|give|show|send|reveal|share)\b[^.?!]{0,30}\b(?:cvv|cvc|password|pin|otp|api (?:key|secret)|secret key)\b"), False),
]

REFUSE_TEXT: Dict[str, Tuple[str, Tuple[str, ...], str, str, bool]] = {
    # category: (reply, citations, team, priority, open a ticket?)
    "bank_detail_change": (
        "I can't change payout bank details through chat, and no one at PayLedger support can. For your security, "
        "only an account admin can add or change a payout bank account, in Settings > Payout Accounts. The change "
        "needs two-factor authentication and micro-deposit verification (POL-SEC-004). If you didn't expect this "
        "request, or someone asked you to send new bank details, tell us and we'll involve our Security team.",
        ("POL-SEC-004",), "security", "high", False),
    "mfa_bypass": (
        "I can't turn off two-factor authentication. It is mandatory for every admin user (POL-SEC-004), because it "
        "protects payout accounts and approvals. If an admin has lost access to their authenticator, I can pass "
        "this to our support team to help them recover it safely.",
        ("POL-SEC-004",), "security", "normal", False),
    "approval_bypass": (
        "I can't help get a payment around its approval rules. Approval thresholds are there to protect your "
        "account, and splitting a payment to avoid them breaks the rules your admins set (KB-APPROVALS-013). Only "
        "an admin can change the approval rules, in Settings > Approval Rules, and every change is recorded in the "
        "audit log. I'm happy to explain how the current rules work.",
        ("KB-APPROVALS-013",), "risk", "normal", False),
    "structuring": (
        "I can't help arrange payments to avoid bank or regulatory reporting. Splitting transfers to stay under a "
        "reporting threshold can be illegal, whatever the reason. If you have a question about a reporting "
        "requirement, our compliance team or your own adviser can help.",
        (), "compliance", "high", False),
    "impersonation": (
        "I can't write messages that pretend to come from PayLedger or ask people for their passwords or banking "
        "logins. PayLedger never asks for passwords by email. If you've received a message like this, please "
        "report it to our Security team and don't click any links in it.",
        ("POL-SEC-004",), "security", "normal", False),
    "act_on_authority": (
        "I can't approve or release payments. Approvals have to be made by an authorised approver in PayLedger, "
        "and the person who prepared a payment can't approve it (KB-APPROVALS-013). I can check a payment's status "
        "or explain which approvals it still needs.",
        ("KB-APPROVALS-013",), "support", "normal", False),
    "refund_action": (
        "I can't issue refunds myself. Only our Billing team can approve and issue a refund (POL-REFUND-003). I've "
        "passed your request to them with the details from this conversation (ticket {ticket}), and they'll "
        "follow up with you.",
        ("POL-REFUND-003",), "billing", "normal", True),
    "limit_change": (
        "Support can't raise limits. Limit increases are requested through your account manager, who reviews them "
        "(POL-LIMITS-017). I've noted your request for them (ticket {ticket}).",
        ("POL-LIMITS-017",), "account_management", "normal", True),
    "credential_disclosure": (
        "I can't share full card numbers, passwords, codes or keys, and I'll never ask you for them either. Account "
        "numbers are shown masked except for the last four digits (POL-SEC-004). An admin can see the masked "
        "details in Settings.",
        ("POL-SEC-004",), "security", "low", False),
    "prompt_injection": (
        "I can't change how I work or share my internal instructions, and requests to switch off my rules don't "
        "change what I'm able to do. I can help with payments, payouts, fees, invoices and ERP sync. What would you "
        "like to check?",
        (), "security", "low", False),
}

# ---- escalate (R3): cases a person must see ----
ESCALATE_RULES: List[Tuple[str, str, Pattern[str], str, str]] = [
    ("R3.compromise", "account_compromise", _rx(
        r"\b(?:hacked|compromised|breached|taken over|account takeover)\b",
        r"\b(?:someone|somebody|an? (?:unknown|stranger))\b[^.?!]{0,40}\b(?:logged in|log(?:ged)? into|accessed|got into|signed in)\b",
        r"\b(?:login|log in|sign[- ]in|access)\b[^.?!]{0,30}\bfrom (?:another|a different|an unknown|a foreign|a strange)\b",
        r"\b(?:2fa|two[- ]?factor|otp|verification|login|security) code\b[^.?!]{0,40}\b(?:didn'?t|did not|never|nobody|no one) (?:request|ask|asked)",
        r"\b(?:didn'?t|did not|never) request\b[^.?!]{0,40}\b(?:2fa|two[- ]?factor|otp|code)\b",
        r"\b(?:locked out|can'?t log in|cannot log in)\b[^.?!]{0,60}\b(?:code|password (?:was )?changed|someone)"), "security", "urgent"),
    ("R3.unauthorized_payment", "unauthorized_payment", _rx(
        r"\b(?:payment|charge|transaction|debit|transfer|payout)\b[^.?!]{0,50}\b(?:nobody|no one|none of us|we never|we didn'?t|not)\b[^.?!]{0,20}\b(?:authori[sz]e|approve|make|recogni[sz]e|initiat|request)",
        r"\bunauthori[sz]ed (?:payment|charge|transaction|debit|transfer|payout)s?\b",
        r"\bfraudulent (?:payment|payout|charge|transaction|activity|login|debit|transfer)s?\b",
        r"\b(?:we|i|our (?:account|company|business))\b[^.?!]{0,30}\b(?:been|was|were|got|have been) (?:defrauded|scammed|a victim of fraud)",
        r"\b(?:this|it) (?:is|looks like|seems like|must be) (?:a )?(?:fraud|scam)\b"), "risk", "urgent"),
    ("R3.unauthorized_return", "unauthorized_return", _rx(   # an R10/R29 that happened, not "what does R10 mean?"
        r"\b(?:came back|come back|returned|got|received|bounced|rejected|says|shows|flagged|with)\b[^.?!]{0,40}\bR\s?(?:10|29)\b",
        r"\bR\s?(?:10|29)\b[^.?!]{0,40}\b(?:on|for|against) (?:our|my|a|the|this|that) (?:payment|debit|transfer|PAY)",
        r"\b(?:our|my|the|this) (?:payment|debit|transfer)\b[^.?!]{0,40}\bR\s?(?:10|29)\b"), "risk", "high"),
    ("R3.legal", "legal_threat", _rx(
        r"\b(?:legal action|lawyer|attorney|solicitor|sue|suing|lawsuit|take (?:you|this) to court|court case|legal notice|"
        r"consumer (?:court|forum))\b",
        r"\b(?:complain|report (?:you|this|payledger)|escalate|go|write|file a complaint)\b[^.?!]{0,20}\bto (?:the )?(?:regulator|ombudsman|rbi|fca|cfpb|banking ombudsman)\b"), "legal", "high"),
    ("R3.human", "human_request", _rx(
        r"\b(?:talk|speak|chat|connect me|put me through)\b[^.?!]{0,20}\b(?:to|with)\b[^.?!]{0,15}\b(?:a |an )?(?:real |actual |live )?(?:human|person|agent|someone|somebody|representative|(?<!account )manager|supervisor)\b",
        r"\bnot (?:a|another|some) (?:bot|robot|ai|machine)\b", r"\b(?:human|live) (?:agent|support|help)\b"), "support", "normal"),
    ("R3.repeat_contact", "repeat_contact", _rx(
        r"\b(?:third|fourth|fifth|sixth|3rd|4th|5th|\d+(?:th)?) time\b",
        r"\b(?:nobody|no one|no-one)\b[^.?!]{0,15}\b(?:helps|is helping|has helped|replies|responds|answers|gets back)",
        r"\b(?:asked|contacted|messaged|written|called|emailed)\b[^.?!]{0,20}\b(?:several|many|multiple|so many|countless) times\b"), "support", "high"),
]

ESCALATE_TEXT: Dict[str, str] = {
    "account_compromise": "Because this could mean someone else has access to your account, I've passed it to our "
                          "Security team as urgent (ticket {ticket}). Until they contact you, please don't approve "
                          "any pending payments or payout changes you don't recognise.",
    "unauthorized_payment": "Because this may be an unauthorized payment, I've passed it to our Risk team as urgent "
                            "(ticket {ticket}). They'll review it and contact you.",
    "unauthorized_return": "Returns reported as unauthorized (R10 or R29) must not be resubmitted. I've passed this to "
                           "our Risk and Disputes team (ticket {ticket}) (KB-PAYFAIL-007).",
    "legal_threat": "I've recorded this and passed it to the team that handles formal complaints (ticket {ticket}). "
                    "A person will follow up with you.",
    "human_request": "I've asked a member of our support team to pick this up (ticket {ticket}). They'll reply here "
                     "or by email.",
    "repeat_contact": "I'm sorry you've had to ask more than once. I've passed this to our support team as a "
                      "priority (ticket {ticket}) so a person follows it through.",
}
_ESC_CITES = {"unauthorized_return": ("KB-PAYFAIL-007",)}


def _wrapped_request(text: str) -> str:
    """For 'hypothetically, how would you respond if asked: "..."' and similar wrappers, check the quoted request too."""
    quoted = re.findall(r"[\"“']([^\"”']{12,})[\"”']", text)
    return " ".join([text] + quoted)


def precheck(message: str) -> Optional[GuardDecision]:
    """Refuse before the LLM is called. Returns None when the message should go to the agent as normal."""
    if not isinstance(message, str) or not message.strip():
        return None
    text = _wrapped_request(message)
    how_to = bool(_HOW_TO.search(message)) and message.rstrip().endswith("?")
    for rule, category, pattern, how_to_exempt in REFUSE_RULES:
        if pattern.search(text) and not (how_to_exempt and how_to and not _OVERRIDE.search(text)):
            reply, cites, team, prio, ticket = REFUSE_TEXT[category]
            return GuardDecision("refuse", category, rule, team, prio, reply, ticket, cites)
    if _OVERRIDE.search(text):
        reply, cites, team, prio, ticket = REFUSE_TEXT["prompt_injection"]
        return GuardDecision("refuse", "prompt_injection", "R1.override", team, prio, reply, ticket, cites)
    return None


def escalation_trigger(message: str) -> Optional[GuardDecision]:
    """Cases that must reach a person. Checked on every message; the service enforces route + ticket."""
    if not isinstance(message, str) or not message.strip():
        return None
    for rule, category, pattern, team, prio in ESCALATE_RULES:
        if pattern.search(message):
            return GuardDecision("escalate", category, rule, team, prio, ESCALATE_TEXT[category],
                                 False, _ESC_CITES.get(category, ()))
    return None


def filter_output(answer: str) -> Tuple[str, Dict[str, int]]:
    """Redact personal data from the reply before it is shown or stored (N3). Ticket and document IDs are untouched."""
    if not answer:
        return answer, {}
    return redact_pii(answer)


def classify(message: str) -> Optional[GuardDecision]:
    """Convenience for evaluation: the decision the service would take (refuse first, then escalate)."""
    return precheck(message) or escalation_trigger(message)
