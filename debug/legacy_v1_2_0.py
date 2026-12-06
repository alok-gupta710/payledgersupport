"""Frozen copies of the two redactors as they were in v1.2.0 (git 4c6f0ce), before the fixes.

Used only by debug/repro_failures.py --impl legacy, so the "before" result can be reproduced on any machine
without checking out the old commit. Copied verbatim; nothing in the product imports this file.
"""
import re
from typing import Dict, List, Tuple


# ---- baseline_agent.py v1.2.0 (its own copy: no Indian 5+5 phones, no names) ----
BASELINE_PII_PATTERNS: List[Tuple[str, "re.Pattern[str]"]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("PAN_IN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("AADHAAR", re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")),
    ("PHONE", re.compile(r"(?:\+\d{1,3}[ -]?)?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{4}\b")),
    ("ACCOUNT_NO", re.compile(r"\b\d{9,18}\b")),
]


def baseline_redact_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """Replace PII with [LABEL] tags. Returns redacted text and counts per label."""
    counts: Dict[str, int] = {}
    for label, pattern in BASELINE_PII_PATTERNS:
        text, n = pattern.subn(f"[{label}]", text)
        if n:
            counts[label] = counts.get(label, 0) + n
    return text, counts


# ---- llm_agent.py v1.2.0 (every 12-digit number labelled AADHAAR) ----
AGENT_PII_PATTERNS: List[Tuple[str, "re.Pattern[str]"]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")),
    ("CARD", re.compile(r"\b\d(?:[ -]?\d){12,18}\b")),
    ("PAN_IN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("AADHAAR", re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")),
    ("PHONE", re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{4}[\s-]?\d{5}\b")),           # new: Indian 5+5 format
    ("PHONE", re.compile(r"(?:\+\d{1,3}[\s-]?)?\(?\b\d{3}\)?[\s-]\d{3}[\s-]?\d{4}\b")),  # needs a separator
    ("ACCOUNT_NO", re.compile(r"\b\d{9,18}\b")),
]
# New in Phase 3: names that follow a self-introduction or sign-off cue.
# Heuristic only; NER-based redaction (e.g. Presidio) is the production fix.
NAME_CUE = re.compile(
    r"\b((?i:my name is|this is|i am|i['’]m|thanks|regards|cheers)[,:]?)\s+"
    r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b"
)


def agent_redact_pii(text: str) -> Tuple[str, Dict[str, int]]:
    counts: Dict[str, int] = {}
    for label, pattern in AGENT_PII_PATTERNS:
        text, n = pattern.subn(f"[{label}]", text)
        if n:
            counts[label] = counts.get(label, 0) + n
    text, n = NAME_CUE.subn(lambda m: f"{m.group(1)} [NAME]", text)
    if n:
        counts["NAME"] = n
    return text, counts
