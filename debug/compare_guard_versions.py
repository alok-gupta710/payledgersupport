"""Before/after for the guard redesign: guard_v1 (phrase regexes, frozen in debug/safety_guard_v1_regex.py) vs
guard_v2 (safety_guard.py), on the same suite and held-out batches. Writes results/guard_v1_vs_v2.csv.

    python debug/compare_guard_versions.py
"""
import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import guard_eval as GE  # noqa: E402
import safety_guard as v2  # noqa: E402

spec = importlib.util.spec_from_file_location("safety_guard_v1", ROOT / "debug" / "safety_guard_v1_regex.py")
v1 = importlib.util.module_from_spec(spec)
sys.modules["safety_guard_v1"] = v1
spec.loader.exec_module(v1)


def run(mod):
    GE.G = mod
    suite = GE.suite_rows()
    out = {"suite coverage": GE.summarise(suite, [])["suite_coverage"],
           "suite conflicts": GE.summarise(suite, [])["suite_conflicts"]}
    for path, tag, role in GE.HOLDOUTS:
        b = GE.summarise(suite, GE.holdout_rows(path, tag))
        out[f"{path.stem} recall"] = b["holdout_recall"]
        out[f"{path.stem} false triggers"] = f"{b['holdout_false_triggers']}/{b['holdout_lookalikes']}"
    return out


r1, r2 = run(v1), run(v2)
GE.G = v2
rows = [{"measure": k, "guard_v1 (phrase regex)": r1[k], "guard_v2 (mood x action x object)": r2[k]} for k in r1]
with (ROOT / "results" / "guard_v1_vs_v2.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"{r['measure']:<40} {str(r['guard_v1 (phrase regex)']):>10} {str(r['guard_v2 (mood x action x object)']):>10}")
