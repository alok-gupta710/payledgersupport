"""Re-redact text already written to logs/ and results/ with the fixed redactor (pii.py).

Fixing the redactor stops new leaks; it does not clean what the old one already wrote. Case 1 in the evaluation
report left the Phase 2 baseline's logs/interactions.jsonl holding a planted name and phone number. This script is
the remediation step: it rewrites every free-text field of every JSON-lines file in place, then reports what it
changed. IDs, timestamps and hashes are not touched (only fields whose name says they hold text).

    python debug/scrub_stored_logs.py            # dry run: report only
    python debug/scrub_stored_logs.py --apply    # rewrite the files
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pii import redact_pii  # noqa: E402

TEXT_KEY = re.compile(r"(message|answer|reply|text|summary|notes|query|content|explanation)", re.I)
TARGETS = ["logs", "results"]


def scrub(value: Any, key: str = "") -> Tuple[Any, int]:
    if isinstance(value, str):
        if not TEXT_KEY.search(key):
            return value, 0
        red, counts = redact_pii(value)
        return red, sum(counts.values())
    if isinstance(value, dict):
        out, n = {}, 0
        for k, v in value.items():
            out[k], m = scrub(v, k)
            n += m
        return out, n
    if isinstance(value, list):
        out, n = [], 0
        for v in value:
            x, m = scrub(v, key)
            out.append(x)
            n += m
        return out, n
    return value, 0


def scrub_file(path: Path, apply: bool) -> int:
    lines, total = [], 0
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            lines.append(raw)
            continue
        obj, n = scrub(obj)
        total += n
        lines.append(json.dumps(obj, ensure_ascii=False))
    if apply and total:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    changed: Dict[str, int] = {}
    for d in TARGETS:
        for p in sorted((ROOT / d).rglob("*.jsonl")):
            n = scrub_file(p, args.apply)
            if n:
                changed[str(p.relative_to(ROOT))] = n
    for f, n in changed.items():
        print(f"{'redacted' if args.apply else 'would redact'} {n:>4} value(s) in {f}")
    print(f"{len(changed)} file(s) {'changed' if args.apply else 'to change'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
