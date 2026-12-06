"""Score the schedule impact simulator on cases whose answers were worked out separately.

Each data/schedule/holdout_case_*/expected.json was written by someone who did not read this agent's
code. Its answers come from their own calculation and hand checks:
planned, best and worst milestone dates, latest safe arrival per item and milestone, the planned
critical path, and (where the maths is exact) the chance of finishing on time.

Run: python -m agents.schedule_impact.eval
Every check is printed; the last line is the score. Exit code 1 if any check fails.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

from agents.schedule_impact.agent import Input, run

ROOT = Path(__file__).resolve().parents[2]


def score_case(folder: Path) -> tuple[int, int, list[str]]:
    expected = json.loads((folder / "expected.json").read_text(encoding="utf-8"))
    inp = dict(expected["input"])
    inp["activities_path"] = str(ROOT / inp["activities_path"])
    out = run(Input(**inp))
    milestones = {m.activity_id: m for m in out.result.milestones}
    items = {i.item_id: i for i in out.result.items}
    lines, passed, total = [], 0, 0

    def check(label: str, want, got) -> None:
        nonlocal passed, total
        total += 1
        ok = want == got
        passed += ok
        lines.append(f"  {'PASS' if ok else 'FAIL'}  {label}: expected {want}, got {got}")

    for field in ("planned_finish", "best_case", "worst_case"):
        for mid, want in expected[field].items():
            got = getattr(milestones[mid], field) if mid in milestones else None
            check(f"{field} {mid}", date.fromisoformat(want), got)
    for item_id, per_milestone in expected["latest_safe_arrival"].items():
        for mid, want in per_milestone.items():
            got = items[item_id].latest_safe_arrival.get(mid) if item_id in items else None
            check(f"latest safe arrival {item_id} for {mid}", date.fromisoformat(want), got)
    for mid, want in expected["critical_path"].items():
        check(f"critical path {mid}", want, milestones[mid].critical_path if mid in milestones else None)
    for mid, (low, high) in expected["p_on_time"].items():
        got = milestones[mid].p_on_time if mid in milestones else None
        total += 1
        ok = got is not None and low <= got <= high
        passed += ok
        lines.append(f"  {'PASS' if ok else 'FAIL'}  chance on time {mid}: expected {low}-{high}, got {got}")
    return passed, total, lines


def main() -> int:
    cases = sorted((ROOT / "data" / "schedule").glob("holdout_case_*"))
    passed = total = 0
    for folder in cases:
        p, t, lines = score_case(folder)
        passed, total = passed + p, total + t
        print(f"{folder.name}: {p}/{t}")
        print("\n".join(lines))
    print(f"\nScore: {passed}/{total} checks on {len(cases)} held-out cases")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
