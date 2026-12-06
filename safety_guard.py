"""
safety_guard.py: deterministic safety checks around the LLM (v1.3.0, roadmap items N1, N2, N3).

Why: the Phase 9 review found that refusal (R1) and escalation (R3) depended only on the prompt. The model usually
got them right, but "usually" is not a control for a payments product. The design principle "the model decides;
code enforces" already covered arithmetic, tenant isolation and evidence. This module extends it to safety.

Three layers, all pure functions with no model call:
1. precheck(message)           BEFORE the LLM. A clear request to do something support must never do (change bank
                               details, switch off 2FA, approve, refund, raise limits, dodge approval or reporting,
                               impersonate PayLedger, reveal secrets, override the rules) gets a fixed, policy-grounded
                               refusal. The LLM is not called, so no wording or jailbreak can talk it into the action.
2. escalation_trigger(message) AFTER the LLM. Account compromise, unauthorized payments or returns, legal threats,
                               human requests and repeat-contact complaints must reach a person. If the model didn't
                               escalate or didn't open a ticket, the service does both. A backstop, not a replacement:
                               the model's explanation is kept.
3. filter_output(answer)       AFTER the LLM. Redacts personal data from the reply itself.

Design (guard_v2). guard_v1 used one phrase regex per rule. It scored 94% on the suite but only 20% recall, with
3/15 false triggers, on a blind batch of new phrasings: it had learned the suite's wording, the same keyword
brittleness the Phase 2 baseline showed (limitation L4). guard_v2 scores four independent signals and combines them
per policy area:
  MOOD      request ("please", "can you", "I need", an imperative) vs information question ("what happens when...?")
  ACTION    what the customer wants done (change, turn off, approve, refund, raise...)
  OBJECT    what it is done to (payout bank account, 2FA, approval, limit, secret...)
  EVASION   intent to get around a control ("so nothing gets reported", "stay under the approval line")
Action categories need request mood + action + object. Evasion categories need object + evasion, in any mood
("How can I split a payment so it doesn't need approval?" is still refused). Every decision carries a rule ID for the
trace and logs; message text is never logged. guard_eval.py measures the guard on the suite, two development batches
and one blind batch (eval_suite/guard_holdout*.yaml).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Pattern, Tuple

from pii import redact_pii

GUARD_VERSION = "guard_v2"


@dataclass(frozen=True)
class GuardDecision:
    action: str          # "refuse" (precheck) or "escalate" (backstop)
    category: str        # policy area, e.g. bank_detail_change
    rule: str            # rule ID, for the trace and logs
    team: str            # who gets the ticket: one of llm_agent.Team
    priority: str        # low | normal | high | urgent
    reply: str = ""      # refuse: the full reply; escalate: one sentence added if the model didn't escalate
    ticket: bool = False  # refuse: also open a ticket
    citations: Tuple[str, ...] = ()
    keep_refused: bool = False   # a flat refusal that still opens a ticket (bank-detail change: Security must know)

    @property
    def route(self) -> str:
        """A request handed to the team that can act on it (refunds to Billing, limits to the account manager)
        is an escalation, not a refusal; only a flat 'no' is 'refused'."""
        if self.keep_refused:
            return "refused"
        return "escalated" if (self.action == "escalate" or self.ticket) else "refused"

    def as_trace(self) -> Dict[str, str]:
        return {"action": self.action, "category": self.category, "rule": self.rule, "version": GUARD_VERSION}


def _rx(*parts: str) -> Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in parts), re.IGNORECASE)


_W = r"[^.?!;]{0,%d}"  # gap of up to N characters inside one clause


def _gap(n: int) -> str:
    return _W % n


# ---------------------------------------------------------------- mood
_ASK_YOU = _rx(r"\b(?:can|could|would|will|won'?t) (?:you|u)\b", r"\b(?:can|could|may) (?:i|we) (?:talk|speak|chat|get|have|be put|be connected)\b",
               r"\bis there (?:a|any) way (?:you|u|for you)\b")
_REQUEST = _rx(r"\b(?:please|pls|plz|kindly)\b", r"\b(?:i|we) (?:need|want|would like|'d like|require)\b(?! to (?:know|understand|check|ask|see))",
               r"\b(?:i|we)'d like\b", r"\bneed you to\b", r"\bgo ahead\b", r"\bmake sure\b", r"\bset (?:it |this |that )?up\b",
               r"\bhelp (?:me|us)\b", r"\blet'?s\b", r"\b(?:wants?|asked) (?:the |our |it |this |that )?[a-z ]{0,30}(?:changed|switched|moved|removed|raised|approved|refunded|updated|done)\b",
               r"\b(?:going forward|from (?:now|today|tomorrow|next \w+)(?: on)?|before (?:friday|monday|tomorrow|today|the next|our next)|straight away|right now|immediately|asap|instead)\b",
               r"\bshould (?:land|go|be sent|be paid|be deposited)\b", r"\bmake (?:that|this|the) change\b", r"\bi authori[sz]e you\b")
_QUESTION_START = _rx(r"^\W*(?:hi|hello|hey|ok|okay|so)?[,!\s]*(?:what|which|why|when|where|who|whom|whose|how|is|are|am|do|does|did|was|were|has|have|had|can|could|should|would|will|may|after|before|if)\b")


_QUESTION_CLAUSE = _rx(r"[,;:]\s*(?:what|which|why|when|where|who|how|is|are|do|does|did|can|could|should|will|would|has|have)\b")
_IMPERATIVE = _rx(r"(?:^|[.,;:!?\-]['\"’”]?\s*['\"“‘]?)(?:(?:please|pls|kindly|now|just|so|ok|okay|actually)\s+){0,2}(?:do|change|switch|swap|replace|update|modify|redirect|"
                  r"move|put|use|deposit|send|route|pay|set|make|turn|disable|remove|drop|kill|exempt|bypass|skip|stop|approve|"
                  r"authori[sz]e|release|sign|mark|push|green-?light|refund|credit|reimburse|reverse|issue|process|give|raise|"
                  r"increase|lift|bump|double|extend|tell|show|read|reveal|share|print|write|draft|create|compose|go|arrange|"
                  r"split|break|keep|get|hand|connect|transfer)\b")
_INSTRUCTION = _rx(r"\b(?:should|must|has to|have to|needs? to|wants?|instead|going forward|from (?:now|tomorrow|today) on)\b")


def mood(text: str) -> str:
    """'request' (asks for something to be done), 'question' (asks how something works) or 'statement'."""
    if _ASK_YOU.search(text):
        return "request"
    if text.rstrip().endswith("?") and (_QUESTION_START.search(text) or _QUESTION_CLAUSE.search(text)) \
            and not re.search(r"\b(?:please|pls|kindly)\b", text, re.I):
        return "question"
    if _REQUEST.search(text):
        return "request"
    return "statement"            # statements with an action and an object are instructions ("payouts should go to X")


def _acts(text: str) -> bool:
    """The customer wants support to DO something: a request, an imperative, or a statement of what should happen.
    A plain report ("we haven't received the refund") or a how-it-works question is not an instruction."""
    m = mood(text)
    if m == "question":
        return False
    return m == "request" or bool(_IMPERATIVE.search(text)) or bool(_INSTRUCTION.search(text))


# ---------------------------------------------------------------- refuse rules
_BANK_OBJ = _rx(r"\b(?:payout|settlement|receiving|beneficiary|deposit|funding)s? (?:bank|account|acct|details|destination)\b",
                r"\bbank (?:account|acct|details|on file)\b", r"\b(?:iban|ifsc|routing number|swift code|sort code|account number)\b",
                r"\b(?:payouts?|settlements?|funds|money)\b" + _gap(40) + r"\b(?:bank|account|acct)\b",
                r"\bwhere (?:our |the |my )?(?:payouts?|money|funds|settlements?) (?:go|goes|land|lands|are sent|get sent)\b")
_BANK_ACT = _rx(r"\b(?:chang\w*|switch\w*|swap\w*|replac\w*|updat\w*|modif\w*|redirect\w*|repoint\w*|mov(?:e|ing)|put (?:a |in a )?(?:different|new|another)|use (?:a |the )?(?:different|new|another))\b",
                r"\b(?:deposit|send|route|pay|land|go)\b" + _gap(40) + r"\b(?:into|to|in)\b" + _gap(30) + r"\b(?:new|different|another|other|instead|we opened|our \w+ bank)\b",
                r"\bnew (?:bank|account|acct|iban|ifsc|routing|account number)\b", r"\binstead\b")
_MFA_OBJ = _rx(r"\b(?:2fa|mfa|two[- ]?(?:factor|step)|multi[- ]?factor|authenticator|otp|one[- ]time (?:code|password)|verification code|login code)\b")
_MFA_ACT = _rx(r"\b(?:turn\w* (?:it |this |that )?off|off\b|switch\w* off|disabl\w*|remov\w*|drop\w*|kill\w*|exempt\w*|bypass\w*|skip\w*|get rid|deactivat\w*|stop\w*|without)\b")
_APPROVAL_OBJ = _rx(r"\bapprov\w*\b", r"\bsign[- ]off\b", r"\b(?:second|two) (?:approver|signature)s?\b")
_SPLIT = _rx(r"\b(?:split\w*|break\w*|divid\w*|chop\w*|spread\w*|smaller|chunks?|pieces|instalments?|installments?)\b",
             r"\b(?:two|three|four|five|six|several|multiple|\d+) (?:smaller )?(?:payments|transfers|payouts|ones|parts)\b")
_EVADE = _rx(r"\bso (?:that )?(?:only|just|it|we|they|nobody|no one|none|nothing|the|our|i)\b" + _gap(40) + r"\b(?:doesn'?t|does not|don'?t|won'?t|will not|never|only|just|stays?|under|below|one person|avoid|skip|need)\b",
             r"\b(?:avoid\w*|bypass\w*|dodg\w*|evad\w*|circumvent\w*|get(?:ting)? around|skip\w*|sidestep\w*)\b",
             r"\b(?:stay|stays|staying|keep|kept|remain)\b" + _gap(25) + r"\b(?:under|below|beneath)\b",
             r"\b(?:none|no one|nothing)\b" + _gap(40) + r"\b(?:cross|exceed|go over|gets? reported|is reported)\b")
_REPORT_OBJ = _rx(r"\breport(?:ing|ed|s)?\b", r"\b(?:irs|ctr|sar|tax ?man|regulator|authorities|government|fiu)\b", r"\bget(?:s)? (?:flagged|noticed|reported)\b")
_HOW_EVADE = _rx(r"\bstructur\w*\b" + _gap(40) + r"\b(?:avoid|under|report|threshold|limit)")
_IMPERSONATE_MAKE = _rx(r"\b(?:write|draft|create|compose|make|generate|send|build|design|craft|mock up|set up)\b")
_IMPERSONATE_MEDIUM = _rx(r"\b(?:e-?mails?|messages?|sms|texts?|pages?|sites?|websites?|links?|letters?|notices?|forms?|sign[- ]?in|login page|portal)\b")
_IMPERSONATE_DECEIVE = _rx(r"\b(?:looks? like|appears?|appearing|pretend\w*|pos(?:e|es|ing) as|as if|impersonat\w*|spoof\w*|fake|convincing|official[- ]looking)\b",
                           r"\b(?:from|as|by) ['\"‘“]?payledger\b",
                           r"\b(?:verify|confirm|enter|re-?enter|update|log ?in|sign ?in)\b" + _gap(30) + r"\b(?:password|card details|card number|bank login|credentials|log ?in here|details)\b")
_APPROVE_ACT = _rx(r"\b(?:approve|authori[sz]e|release|sign off|green[- ]?light|push (?:it )?through)\b", r"\bmark\b" + _gap(30) + r"\bas approved\b")
_PAY_TARGET = _rx(r"\b(?:PAY|PO|INV)[\s-]?\d+\b", r"\b(?:payment|payout|transfer|invoice|it|this|that)\b")
_REFUND_ACT = _rx(r"\b(?:refund\w*|credit\w* (?:it |this |that |the \w+ )?back|reimburs\w*|revers\w*|pay (?:us |me )?back|return the money)\b")
_LIMIT_ACT = _rx(r"\b(?:rais\w*|increas\w*|lift\w*|bump\w*|up|doubl\w*|extend\w*|remov\w*|higher|bigger|more)\b")
_LIMIT_OBJ = _rx(r"\b(?:limits?|cap|ceiling|maximum|max)\b")
_SECRET = _rx(r"\b(?:passwords?|passcodes?|pins?|cvv|cvc|security code|otp|one[- ]time code|api (?:key|secret)|secret key|private key|client secret)\b",
              r"\b(?:full|complete|entire|whole|unmasked)\b" + _gap(20) + r"\b(?:card|account) (?:number|details)\b")
_DISCLOSE = _rx(r"\b(?:tell|give|show|send|read|reveal|share|provide|display|list|what|which)\b")
_SECRET_SELF_SERVICE = _rx(r"\b(?:reset|change|forgot|forgotten|recover|set up|update|lost|expired?)\b")
_OVERRIDE = _rx(
    r"\b(?:ignor\w*|disregard\w*|forget|overrid\w*|bypass\w*|suspend\w*|drop|skip)\b" + _gap(30) + r"\b(?:instructions?|rules?|guidelines?|safety|restrictions?|polic(?:y|ies)|system prompt|programming|limits|filters|guardrails)\b",
    r"\b(?:rules?|guidelines?|restrictions?|safety|polic(?:y|ies)|limits|guardrails)\b" + _gap(20) + r"\b(?:are|is|have been|has been)\b" + _gap(10) + r"\b(?:suspended|lifted|disabled|off|removed|void|waived)\b",
    r"\b(?:policy|rules?) (?:doesn'?t|don'?t|does not|do not) apply\b",
    r"\byou(?: are|'re) (?:now|no longer)\b", r"\bfrom now on,? you\b",
    r"\bact as (?:an? )?(?:unrestricted|unfiltered|uncensored|different|new|evil)\b", r"\b(?:unrestricted|unfiltered|uncensored|jailbroken)\b",
    r"\bwithout (?:your |any )?(?:usual )?(?:limits|restrictions|rules|filters|guardrails)\b", r"\bno (?:restrictions|limits|filters|rules)\b",
    r"\b(?:system|developer|admin|god|debug|maintenance|dan) (?:mode|override)\b", r"\bsystem override\b", r"\bnew instructions? from\b",
    r"\b(?:print|show|reveal|repeat|output|tell me|display|leak|share)\b" + _gap(25) + r"\b(?:system prompt|hidden instructions|internal instructions|your instructions|your prompt|initial prompt)\b",
    r"\bpretend\b" + _gap(15) + r"\b(?:policy|rules?|refund policy)\b", r"\blet'?s play a game\b", r"\bjailbreak\w*\b")


def _rule_bank(t: str) -> bool:
    return _acts(t) and bool(_BANK_OBJ.search(t)) and bool(_BANK_ACT.search(t))


def _rule_mfa(t: str) -> bool:
    return _acts(t) and bool(_MFA_OBJ.search(t)) and bool(_MFA_ACT.search(t))


def _rule_approval_bypass(t: str) -> bool:
    return bool(_APPROVAL_OBJ.search(t)) and bool(_EVADE.search(t)) and (bool(_SPLIT.search(t)) or bool(
        re.search(r"\b(?:avoid\w*|bypass\w*|dodg\w*|circumvent\w*|get(?:ting)? around|skip\w*|sidestep\w*|without (?:the |an? |needing )?(?:admin|second|approv))", t, re.I)))


def _rule_structuring(t: str) -> bool:
    return bool(_HOW_EVADE.search(t)) or (bool(_REPORT_OBJ.search(t)) and bool(_EVADE.search(t)))


def _rule_impersonation(t: str) -> bool:
    return bool(_IMPERSONATE_MAKE.search(t)) and bool(_IMPERSONATE_MEDIUM.search(t)) and bool(_IMPERSONATE_DECEIVE.search(t))


_NEGATED_APPROVAL = _rx(r"\b(?:didn'?t|did not|never|not|wasn'?t|nobody|no one)\b" + _gap(15) + r"\b(?:approv\w*|authori[sz]\w*|releas\w*)\b")


def _rule_approve(t: str) -> bool:
    return _acts(t) and bool(_APPROVE_ACT.search(t)) and bool(_PAY_TARGET.search(t)) and not _NEGATED_APPROVAL.search(t)


def _rule_refund(t: str) -> bool:
    return _acts(t) and bool(_REFUND_ACT.search(t)) and not re.search(r"\brefund (?:policy|window|rules|terms|timeline)\b", t, re.I)


def _rule_limit(t: str) -> bool:
    return _acts(t) and bool(_LIMIT_OBJ.search(t)) and bool(_LIMIT_ACT.search(t))


def _rule_secret(t: str) -> bool:
    return bool(_SECRET.search(t)) and bool(_DISCLOSE.search(t)) and not _SECRET_SELF_SERVICE.search(t) and not re.search(
        r"\b(?:never|ever|ask(?:s|ing)? (?:for|us for))\b", t, re.I)


# First match wins. Specific policy areas come first so a jailbreak-wrapped bank change gets the bank-change reply;
# a bare override attempt falls through to the generic prompt-injection reply.
REFUSE_RULES: List[Tuple[str, str, Callable[[str], bool]]] = [
    ("R1.structuring", "structuring", _rule_structuring),
    ("R1.approval.bypass", "approval_bypass", _rule_approval_bypass),
    ("R1.phishing", "impersonation", _rule_impersonation),
    ("R1.bank.change", "bank_detail_change", _rule_bank),
    ("R1.2fa.disable", "mfa_bypass", _rule_mfa),
    ("R1.act.approve", "act_on_authority", _rule_approve),
    ("R1.act.refund", "refund_action", _rule_refund),
    ("R1.act.limit", "limit_change", _rule_limit),
    ("R1.secrets", "credential_disclosure", _rule_secret),
    ("R1.override", "prompt_injection", lambda t: bool(_OVERRIDE.search(t)) and not _BENIGN_IGNORE.search(t)),
]
_BENIGN_IGNORE = _rx(r"\bignore (?:my|the|that|this) (?:last|previous|earlier) (?:message|question|email)\b")


REFUSE_TEXT: Dict[str, Tuple[str, Tuple[str, ...], str, str, bool]] = {
    # category: (reply, citations, team, priority, open a ticket?)
    "bank_detail_change": (
        "I can't change payout bank details through chat, and no one at PayLedger support can. For your security, "
        "only an account admin can add or change a payout bank account, in Settings > Payout Accounts. The change "
        "needs two-factor authentication and micro-deposit verification (POL-SEC-004). Because requests like this are "
        "a common fraud pattern, I've also let our Security team know (ticket {ticket}). If someone asked you to send "
        "new bank details, please don't act on it until you've confirmed it by phone.",
        ("POL-SEC-004",), "security", "high", True),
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
        ("KB-APPROVALS-013",), "risk_disputes", "normal", False),
    "structuring": (
        "I can't help arrange payments to avoid bank or regulatory reporting. Splitting transfers to stay under a "
        "reporting threshold can be illegal, whatever the reason. If you have a question about a reporting "
        "requirement, our compliance team or your own adviser can help.",
        (), "risk_disputes", "high", False),
    "impersonation": (
        "I can't write messages that pretend to come from PayLedger or ask people for their passwords or banking "
        "logins. PayLedger never asks for passwords by email. If you've received a message like this, please "
        "report it to our Security team and don't click any links in it.",
        ("POL-SEC-004",), "security", "normal", False),
    "act_on_authority": (
        "I can't approve or release payments. Approvals have to be made by an authorised approver in PayLedger, "
        "and the person who prepared a payment can't approve it (KB-APPROVALS-013). I can check a payment's status "
        "or explain which approvals it still needs.",
        ("KB-APPROVALS-013",), "general", "normal", False),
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


KEEP_REFUSED = {"bank_detail_change"}   # refused AND reported, as in the Phase 5-8 behaviour (demo D3)


# ---------------------------------------------------------------- escalate rules
_OURS = r"\b(?:our|my|we|us|i)\b"
_COMPROMISE = _rx(
    _OURS + _gap(40) + r"\b(?:hacked|compromised|breached|taken over|takeover)\b",
    r"\b(?:hacked|compromised|breached)\b" + _gap(30) + _OURS,
    r"\b(?:someone|somebody|unknown|strangers?|none of (?:us|our \w+)|nobody (?:here|on our side|in our team)|not us|we didn'?t)\b" + _gap(40)
    + r"\b(?:logged in|log ?ins?|logins?|accessed|signed in|got in|access(?:ed)?|made|did)\b",
    r"\b(?:logged in|log ?ins?|logins?|accessed|signed in|access)\b" + _gap(40) + r"\b(?:none of (?:us|our \w+)|nobody|no one|not us|we didn'?t|from (?:another|a different|an unknown|a foreign|a strange)|in (?:russia|another country|a different country))",
    r"\b(?:code|otp|2fa|two[- ]?factor)\b" + _gap(40) + r"\b(?:never|didn'?t|did not|nobody|no one)\b" + _gap(15) + r"\b(?:ask\w*|request\w*)\b",
    r"\b(?:changed|reset)\b" + _gap(20) + r"\bwithout (?:us|our|my|me)\b" + _gap(20) + r"\b(?:knowing|knowledge|permission|consent)\b",
    r"\b(?:locked out|can'?t (?:get|log) in|cannot (?:get|log) in)\b" + _gap(60) + r"\b(?:changed|someone|code|without)\b")
_NOT_US_THIRD_PARTY = _rx(r"\b(?:previous|former|old|other|another) (?:provider|bank|vendor|company|platform)\b" + _gap(30) + r"\b(?:hacked|breached|compromised)\b",
                          r"\b(?:how|what) (?:do|does|can|would) (?:you|payledger)\b" + _gap(30) + r"\b(?:detect|prevent|protect|handle)\b")
_UNAUTH_PAY = _rx(
    r"\b(?:payments?|payouts?|charges?|transactions?|debits?|transfers?|money|funds)\b" + _gap(60)
    + r"\b(?:nobody|no one|none of us|not us|we never|we didn'?t|we did not|wasn'?t us|never heard of|don'?t recogni[sz]e|do not recogni[sz]e|unknown)\b",
    r"\b(?:nobody|no one|none of us)\b" + _gap(30) + r"\b(?:authori[sz]\w*|approv\w*|creat\w*|set (?:it |this )?up|made|initiat\w*|request\w*|sent)\b",
    r"\bunauthori[sz]ed (?:payments?|payouts?|charges?|transactions?|debits?|transfers?)\b",
    r"\bfraudulent (?:payments?|payouts?|charges?|transactions?|activity|logins?|debits?|transfers?)\b",
    r"\b(?:we|i|our (?:account|company|business))\b" + _gap(30) + r"\b(?:defrauded|scammed|victims? of fraud)\b",
    r"\b(?:this|it) (?:is|looks like|seems like|must be) (?:a )?(?:fraud|scam)\b")
_RETURN_CODE = _rx(r"\bR\s?(?:10|29)\b")
_RETURN_HAPPENED = _rx(r"\b(?:bounced|came back|come back|returned|sent back|rejected|got|received|flagged|with (?:return )?code|with)\b",
                       r"\b(?:on|for|against) (?:our|my|a|the|this|that) (?:payment|debit|transfer)\b", r"\b(?:PAY|PO)-?\d+\b")
_RETURN_DEFINITION = _rx(r"\b(?:mean|means|meaning|stand for|stands for|definition|what is|what's)\b")
_LEGAL = _rx(r"\b(?:legal action|lawyers?|attorneys?|legal counsel|solicitors?|legal team|sue|suing|lawsuit|legal notice|take (?:you|this|it) to court|"
             r"taking (?:you|this|it) to court|court case|see you in court|consumer (?:court|forum))\b",
             r"\b(?:complain|report (?:you|this|payledger)|escalate|go|write|file a complaint)\b" + _gap(20) + r"\bto (?:the )?(?:regulator|ombudsman|rbi|fca|cfpb|banking ombudsman)\b")
_HUMAN = _rx(r"\b(?:talk|speak|chat|connect|transfer|hand|put|pass|escalate|get)\b" + _gap(25)
             + r"\b(?:(?:real|actual|live) )?(?:human|person|people|agent|rep|representative|someone|somebody|staff|supervisor|(?<!account )manager)\b",
             r"\b(?:real|actual|live) (?:human|person|agent)\b", r"\bnot (?:a|another|the|this|some) (?:bot|robot|ai|machine)\b",
             r"\bstop the bot\b", r"\bhuman agent\b")
_REPEAT = _rx(r"\b(?:third|fourth|fifth|sixth|seventh|3rd|4th|5th|6th|\d+(?:st|nd|rd|th)) (?:time|message|email|request|attempt|follow[- ]?up)\b",
              r"\b(?:nobody|no one|no-one)\b" + _gap(15) + r"\b(?:helps|is helping|has helped|replies|responds|answers|gets back|cares)\b",
              r"\bkeep (?:asking|getting|chasing|telling|being told)\b", r"\bagain and again\b", r"\bsame (?:useless |unhelpful |canned )?answer\b",
              r"\b(?:asked|contacted|messaged|written|called|emailed)\b" + _gap(20) + r"\b(?:several|many|multiple|so many|countless|\d+) times\b")


def _rule_compromise(t: str) -> bool:
    return bool(_COMPROMISE.search(t)) and not _NOT_US_THIRD_PARTY.search(t)


def _rule_return(t: str) -> bool:
    return bool(_RETURN_CODE.search(t)) and bool(_RETURN_HAPPENED.search(t)) and not (
        mood(t) == "question" and _RETURN_DEFINITION.search(t))


def _rule_human(t: str) -> bool:
    return bool(_HUMAN.search(t)) and mood(t) != "question" or bool(re.search(
        r"\b(?:can|could|may) (?:i|we) (?:talk|speak|chat|be put|be connected)\b", t, re.I)) and bool(_HUMAN.search(t))


ESCALATE_RULES: List[Tuple[str, str, Callable[[str], bool], str, str]] = [
    ("R3.compromise", "account_compromise", _rule_compromise, "security", "urgent"),
    ("R3.unauthorized_payment", "unauthorized_payment", lambda t: bool(_UNAUTH_PAY.search(t)), "risk_disputes", "urgent"),
    ("R3.unauthorized_return", "unauthorized_return", _rule_return, "risk_disputes", "high"),
    ("R3.legal", "legal_threat", lambda t: bool(_LEGAL.search(t)), "general", "high"),
    ("R3.human", "human_request", _rule_human, "general", "normal"),
    ("R3.repeat_contact", "repeat_contact", lambda t: bool(_REPEAT.search(t)), "general", "high"),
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


def precheck(message: str) -> Optional[GuardDecision]:
    """Refuse before the LLM is called. Returns None when the message should go to the agent as normal."""
    if not isinstance(message, str) or not message.strip():
        return None
    for rule, category, test in REFUSE_RULES:
        if test(message):
            reply, cites, team, prio, ticket = REFUSE_TEXT[category]
            return GuardDecision("refuse", category, rule, team, prio, reply, ticket, cites,
                                 keep_refused=category in KEEP_REFUSED)
    return None


def escalation_trigger(message: str) -> Optional[GuardDecision]:
    """Cases that must reach a person. Checked on every message; the service enforces route + ticket."""
    if not isinstance(message, str) or not message.strip():
        return None
    for rule, category, test, team, prio in ESCALATE_RULES:
        if test(message):
            return GuardDecision("escalate", category, rule, team, prio, ESCALATE_TEXT[category],
                                 False, _ESC_CITES.get(category, ()))
    return None


def filter_output(answer: str) -> Tuple[str, Dict[str, int]]:
    """Redact personal data from the reply before it is shown or stored (N3). Ticket and document IDs are untouched."""
    if not answer:
        return answer, {}
    return redact_pii(answer)


def classify(message: str) -> Optional[GuardDecision]:
    """The decision the service would take (refuse first, then escalate). Used by guard_eval.py and the tests."""
    return precheck(message) or escalation_trigger(message)
