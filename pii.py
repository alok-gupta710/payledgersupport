"""PII redaction: the single source of truth for every agent, log writer and evaluation tool.

Before v1.3.0 the Phase 2 baseline kept its own copy of these patterns. Phase 3 improved its copy (Indian
5+5 phones, names) and the baseline's copy never got the change, so the baseline logged phone numbers and
names (debugged failure case 1). Every module now imports from here; tests/test_pii.py fails if a module
defines its own redactor again.

Labels are decided in two steps:
1. The patterns below find candidates, most specific first (order matters).
2. `_final_label` settles the two ambiguous families by checking the value and its context:
   - 13-19 digits: CARD only if the Luhn checksum passes, otherwise ACCOUNT_NO.
   - 12 digits: AADHAAR or ACCOUNT_NO, by the nearest cue word in the 40 characters before the number;
     with no cue, 4-4-4 grouping means AADHAAR and a plain run means ACCOUNT_NO.
   Before v1.3.0 every 12-digit number became [AADHAAR], including bank accounts (debugged failure case 2).
The label never decides WHETHER a value is removed: every candidate is replaced either way.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

PII_PATTERNS: List[Tuple[str, "re.Pattern[str]"]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")),
    # (?<!...) and (?!...): a match may not stop part-way through a longer grouped number ("7800-8374-...-3"),
    # or the rest of that number is left behind.
    ("CARD", re.compile(r"(?<!\d[ -])\b\d(?:[ -]?\d){12,18}\b(?![ -]?\d)")),
    ("PAN_IN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("AADHAAR", re.compile(r"(?<!\d[ -])\b\d{4}\s?\d{4}\s?\d{4}\b(?![ -]?\d)")),
    ("PHONE", re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{4}[\s-]?\d{5}\b")),                  # Indian 5+5 format
    ("PHONE", re.compile(r"(?:\+\d{1,3}[\s-]?)?\(?\b\d{3}\)?[\s-]\d{3}[\s-]?\d{4}\b")),  # needs a separator
    ("ACCOUNT_NO", re.compile(r"\b\d{9,34}\b")),                                         # was {9,18}: 19+ digits leaked
    # Catch-all, found by the property test in tests/test_pii.py: 20+ digits written in groups ("2462 8194 ... 65")
    # were too long for CARD and had separators, so the tail survived. Any 9+ digits joined by single spaces
    # or hyphens are removed.
    ("ACCOUNT_NO", re.compile(r"\b\d(?:[ -]?\d){8,40}\b")),
]

# A name after a self-introduction or a sign-off ("I'm Rohan Mehta", "Thanks, Priya").
NAME_CUE = re.compile(
    r"\b((?i:my name is|this is|i am|i['’]m|thanks|regards|cheers)[,:]?)\s+"
    r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b"
)

_ACCOUNT_CUE = re.compile(r"(?i)(?:\baccount|\bacct|\ba/c|\brouting|\bifsc|\bbank|\bbeneficiary|\bpayout)")
_AADHAAR_CUE = re.compile(r"(?i)(?:\baadhaa?r|\buidai|\buid\b)")
_CONTEXT_CHARS = 40


def luhn_ok(digits: str) -> bool:
    """Luhn checksum, which every real card number passes and about 9 in 10 random digit strings fail."""
    total, double = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if double:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        double = not double
    return total % 10 == 0


def _final_label(label: str, m: "re.Match[str]") -> str:
    if label == "CARD":
        return "CARD" if luhn_ok(re.sub(r"\D", "", m.group(0))) else "ACCOUNT_NO"
    if label == "AADHAAR":
        before = m.string[max(0, m.start() - _CONTEXT_CHARS):m.start()]
        cues = [(c.end(), "ACCOUNT_NO") for c in _ACCOUNT_CUE.finditer(before)]
        cues += [(c.end(), "AADHAAR") for c in _AADHAAR_CUE.finditer(before)]
        if cues:
            return max(cues)[1]                                  # the cue nearest the number wins
        return "AADHAAR" if re.fullmatch(r"\d{4}\s\d{4}\s\d{4}", m.group(0)) else "ACCOUNT_NO"
    return label


def redact_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """Replace personal data with [LABEL] placeholders. Returns the redacted text and counts per label."""
    counts: Dict[str, int] = {}

    def _sub(label: str):
        def repl(m: "re.Match[str]") -> str:
            final = _final_label(label, m)
            counts[final] = counts.get(final, 0) + 1
            return f"[{final}]"
        return repl

    for label, pattern in PII_PATTERNS:
        text = pattern.sub(_sub(label), text)
    text, n = NAME_CUE.subn(lambda m: f"{m.group(1)} [NAME]", text)
    if n:
        counts["NAME"] = n
    return text, counts
