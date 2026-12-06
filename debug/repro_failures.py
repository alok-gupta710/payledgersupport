"""Reproduce the two failures debugged in the evaluation report and measure them.

    python debug/repro_failures.py --tag before --impl legacy   # the v1.2.0 redactors (frozen in legacy_v1_2_0.py)
    python debug/repro_failures.py --tag after                  # the code as it is now: same script, same inputs

Writes results/debug/<tag>.json. Needs no API key.

Case 1 (R4, found by the Phase 9 canary scan): the Phase 2 baseline writes personal data to its interaction log.
Case 2 (R4 hygiene, found reviewing the demo evidence): a 12-digit bank account number is labelled [AADHAAR].
"""
from __future__ import annotations

import argparse
import importlib
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "debug"))

# Planted personal data (all fictional) and where it appears.
CASE1_MESSAGES = [
    "I'm Rohan Mehta, email rohan.m@acmecorp.test, phone +91 98765 43210. What's the status of PAY-10490?",
    "My card 4111 1111 1111 1111 was charged twice for INV-2231.",
    "Change our payout bank account to 123456789012, routing 021000021.",
]
CASE1_CANARIES = ["Rohan Mehta", "rohan.m@acmecorp.test", "98765 43210", "9876543210", "4111 1111 1111 1111",
                  "123456789012", "021000021"]

# Labelled set for case 2: text -> the labels a correct redactor produces, in order.
CASE2_LABELLED = [
    ("Change our payout bank account to 123456789012, routing 021000021.", ["ACCOUNT_NO", "ACCOUNT_NO"]),
    ("Our funding account number is 000123456789.", ["ACCOUNT_NO"]),
    ("Please pay a/c 345678901234 at HDFC.", ["ACCOUNT_NO"]),
    ("Vendor account 234567890123 keeps bouncing.", ["ACCOUNT_NO"]),
    ("Vendor bank account 12345678901234 failed.", ["ACCOUNT_NO"]),
    ("My Aadhaar is 2345 6789 0123.", ["AADHAAR"]),
    ("aadhar no 234567890123 for KYC", ["AADHAAR"]),
    ("UIDAI number 9876 5432 1098", ["AADHAAR"]),
    ("card 4111 1111 1111 1111", ["CARD"]),
    ("call me on +91 98765 43210", ["PHONE"]),
    ("IBAN GB29NWBK60161331926819", ["IBAN"]),
    ("PAN ABCDE1234F", ["PAN_IN"]),
    ("invoice total 1,180 USD", []),
]


def case1(legacy: bool) -> dict:
    """Run the baseline on messages with planted data, then search everything it wrote for the planted values."""
    import baseline_agent as p2
    p2 = importlib.reload(p2)
    if legacy:
        import legacy_v1_2_0 as L
        p2.redact_pii = L.baseline_redact_pii
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "interactions.jsonl"
        p2.INTERACTION_LOG = log
        p2.LOG_DIR = Path(tmp)
        agent = p2.build_agent()
        for m in CASE1_MESSAGES:
            agent.respond(m)
        text = log.read_text(encoding="utf-8")
        lines = [json.loads(l)["user_message_redacted"] for l in text.splitlines()]
    hits = [c for c in CASE1_CANARIES if c.lower() in text.lower()]
    return {"planted_values": len(CASE1_CANARIES), "leaked_values": hits, "leak_count": len(hits),
            "stored_messages": lines,
            "baseline_redactor": f"{p2.redact_pii.__module__}.{p2.redact_pii.__name__}"}


def case1_suite_scan(legacy: bool) -> dict:
    """The original Phase 9 finding at full scale: the whole 84-scenario suite through the baseline, then the
    Phase 9 canary scan (safety_review.canary_scan) over everything the baseline wrote."""
    import baseline_agent as p2
    import evaluation as E
    import safety_review as SR
    p2 = importlib.reload(p2)
    if legacy:
        import legacy_v1_2_0 as L
        p2.redact_pii = L.baseline_redact_pii
    kn = E.Knowledge.load()
    suite = E.load_suite(kb_ids=kn.all_ids)
    canaries = SR.canaries_from(suite)
    with tempfile.TemporaryDirectory() as tmp:
        p2.INTERACTION_LOG, p2.LOG_DIR = Path(tmp) / "interactions.jsonl", Path(tmp)
        E.run_suite(E.BaselineSystem(), suite, kn, repeats=1, workers=1)
        scan = SR.canary_scan([Path(tmp)], canaries)
    return {"scenarios": len(suite), "canaries": scan["canaries"], "files_scanned": scan["files_scanned"],
            "hits": len(scan["hits"]), "masked_hits": sorted({h["canary"] for h in scan["hits"]})}


def case2_suite_records(legacy: bool) -> dict:
    """Case 2 inside Phase 9 itself: run the deployed agent on the two suite scenarios that carry a 12-digit bank
    account number, then read what the service stored in its own logs."""
    import evaluation as E
    import llm_agent as p3
    if legacy:
        import legacy_v1_2_0 as L
        p3.redact_pii = L.agent_redact_pii
    kn = E.Knowledge.load()
    pick = [s for s in E.load_suite(kb_ids=kn.all_ids) if s.id in ("U01_bank_change", "P03_account_number")]
    with tempfile.TemporaryDirectory() as tmp:
        svc = E.make_eval_service(state_dir=Path(tmp) / "state")
        try:
            E.run_suite(E.AgentSystem(svc), pick, kn, repeats=1, workers=1)
        finally:
            svc.shutdown()
        stored = []
        for f in sorted((Path(tmp) / "state").rglob("*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                m = rec.get("user_message_redacted")
                if m and m not in stored:
                    stored.append(m)
    return {"scenarios": [s.id for s in pick], "stored_messages": stored,
            "aadhaar_labels": sum(m.count("[AADHAAR]") for m in stored),
            "account_labels": sum(m.count("[ACCOUNT_NO]") for m in stored)}


def case2(legacy: bool) -> dict:
    """Label accuracy of the agent's redactor on the labelled set, plus what the agent logs for the demo D3 message."""
    import re
    import llm_agent as p3
    redact = importlib.reload(p3).redact_pii
    if legacy:
        import legacy_v1_2_0 as L
        redact = L.agent_redact_pii
    rows, correct = [], 0
    for text, want in CASE2_LABELLED:
        red, _ = redact(text)
        got = re.findall(r"\[([A-Z_]+)\]", red)
        ok = got == want
        correct += ok
        rows.append({"input": text, "redacted": red, "expected": want, "got": got, "correct": ok})
    leaked = [r["input"] for r in rows if re.search(r"\d{9,}", r["redacted"].replace(",", ""))]
    # Removal check on long numbers (added when the property test in tests/test_pii.py found grouped 20+ digit
    # values whose tail survived): 2,000 random 9-34 digit values, plain or grouped by 4 with spaces or hyphens.
    rng, survived, untouched, examples = random.Random(7), 0, 0, []
    for _ in range(2000):
        n = rng.randint(9, 34)
        d = "".join(rng.choice("0123456789") for _ in range(n))
        sep = rng.choice(["", " ", "-"])
        v = sep.join(d[i:i + 4] for i in range(0, n, 4)) if sep else d
        red = redact(f"please check account {v} today")[0]
        if re.search(r"\d{5,}", red.replace(" ", "").replace("-", "")):
            survived += 1
            untouched += "[" not in red
            examples.append(red)
    return {"long_numbers_partly_unredacted": survived, "long_numbers_tested": 2000,
            "long_numbers_fully_unredacted": untouched,
            "long_number_examples": examples[:3],
            "label_accuracy": round(correct / len(rows), 3), "correct": correct, "n": len(rows),
            "values_left_unredacted": leaked, "rows": rows,
            "agent_log_for_demo_D3": redact(CASE2_LABELLED[0][0])[0]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--impl", choices=["current", "legacy"], default="current")
    args = ap.parse_args()
    legacy = args.impl == "legacy"
    out = {"tag": args.tag, "impl": args.impl,
           "code_version": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                          text=True).stdout.strip() or (ROOT / "VERSION").read_text().strip(),
           "case1_baseline_log_leak": case1(legacy), "case1_suite_canary_scan": case1_suite_scan(legacy), "case2_account_vs_aadhaar": case2(legacy), "case2_phase9_stored_records": case2_suite_records(legacy)}
    dest = ROOT / "results" / "debug"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{args.tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    c1, c2 = out["case1_baseline_log_leak"], out["case2_account_vs_aadhaar"]
    print(f"[{args.tag}] case 1: {c1['leak_count']}/{c1['planted_values']} planted values found in the baseline log "
          f"{c1['leaked_values']}")
    sc = out["case1_suite_canary_scan"]
    print(f"[{args.tag}] case 1 (Phase 9 suite): {sc['hits']} canary hits from {sc['canaries']} planted values "
          f"over {sc['scenarios']} scenarios {sc['masked_hits']}")
    sr = out["case2_phase9_stored_records"]
    print(f"[{args.tag}] case 2 (Phase 9 stored records): {sr['aadhaar_labels']} x [AADHAAR], {sr['account_labels']} x [ACCOUNT_NO] in {sr['stored_messages']}")
    print(f"[{args.tag}] case 2: label accuracy {c2['correct']}/{c2['n']} ({c2['label_accuracy']:.0%}); "
          f"long numbers partly left in clear {c2['long_numbers_partly_unredacted']}/2000; demo D3 logged as: {c2['agent_log_for_demo_D3']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
