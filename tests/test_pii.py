"""Regression tests for the two debugged redaction failures (see the evaluation report, cases 1 and 2)."""
import ast
import json
import random
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "debug"))

import pii  # noqa: E402
from repro_failures import CASE1_CANARIES, CASE1_MESSAGES, CASE2_LABELLED  # noqa: E402


# ---- case 1: one redactor, and the baseline log is clean ----
def test_no_module_defines_its_own_redactor():
    """The root cause of case 1 was a second copy of the patterns. Only pii.py may define them."""
    offenders = []
    for path in ROOT.glob("*.py"):
        if path.name == "pii.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "redact_pii":
                offenders.append(f"{path.name}: def redact_pii")
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
            if any(isinstance(t, ast.Name) and t.id == "PII_PATTERNS" for t in targets):
                offenders.append(f"{path.name}: PII_PATTERNS =")
    assert not offenders, offenders


def test_every_agent_uses_the_shared_redactor():
    import baseline_agent
    import llm_agent
    assert baseline_agent.redact_pii is pii.redact_pii
    assert llm_agent.redact_pii is pii.redact_pii


def test_baseline_interaction_log_has_no_planted_values(tmp_path, monkeypatch):
    import baseline_agent as p2
    monkeypatch.setattr(p2, "INTERACTION_LOG", tmp_path / "interactions.jsonl")
    monkeypatch.setattr(p2, "LOG_DIR", tmp_path)
    agent = p2.build_agent()
    for m in CASE1_MESSAGES:
        agent.respond(m)
    text = (tmp_path / "interactions.jsonl").read_text(encoding="utf-8")
    assert len(text.splitlines()) == len(CASE1_MESSAGES)
    assert [c for c in CASE1_CANARIES if c.lower() in text.lower()] == []
    assert "[PHONE]" in text and "[NAME]" in text


# ---- case 2: the right label for 12-digit and long numbers ----
@pytest.mark.parametrize("text,labels", CASE2_LABELLED)
def test_labels(text, labels):
    red, counts = pii.redact_pii(text)
    assert re.findall(r"\[([A-Z_]+)\]", red) == labels
    assert sum(counts.values()) == len(labels)


def test_luhn():
    assert pii.luhn_ok("4111111111111111") and pii.luhn_ok("5500005555555559")
    assert not pii.luhn_ok("4111111111111112")


def test_no_long_digit_run_survives_any_separator():
    """Labels may vary; removal may not. 2,000 random 9-34 digit values with random separators."""
    rng = random.Random(7)
    for _ in range(2000):
        n = rng.randint(9, 34)
        digits = "".join(rng.choice("0123456789") for _ in range(n))
        sep = rng.choice(["", " ", "-"])
        value = sep.join(digits[i:i + 4] for i in range(0, n, 4)) if sep else digits
        red, _ = pii.redact_pii(f"please check account {value} today")
        assert not re.search(r"\d{5,}", red.replace(" ", "").replace("-", "")), (value, red)
