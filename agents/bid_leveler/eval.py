"""Score the bid leveler against hand-written answer keys.

Run: python -m agents.bid_leveler.eval data/bids/case_01 [more case folders]
Each folder holds input.json (the agent input) and expected.json (the answer key).
For an honest score, include cases nobody looked at while tuning the prompt.

Answer key format: see data/bids/case_01/expected.json. Optional extras:
- leave a field out of a vendor's entry to skip checking it
- a risky term can be a list of acceptable kinds, e.g. ["other", "extra_charges"]
- "quoted_adders" per vendor: prices the bid itself gives for items it excludes, e.g. {"spare_parts": 2150}
- "recommended_vendor_id" can be a list when the answer is a near tie that must go to a person anyway
- "needs_human": true/false checks whether the agent hands the decision to a person
- "model_numbers" per vendor: model numbers the bid names, e.g. ["APX-LV2000-480"]
"""

import json
import sys
from pathlib import Path

from agents.bid_leveler.agent import Input, Result, _alnum, run
from shared.schemas import AgentOutput

FIELDS = ("base_price", "lead_time_weeks_min", "lead_time_weeks_max", "validity_days")


def score(output: AgentOutput[Result], expected: dict) -> tuple[dict[str, list[int]], list[str]]:
    """Compare one output with its answer key. Returns {check: [right, total]} and what was missed."""
    checks: dict[str, list[int]] = {}
    misses: list[str] = []

    def check(name: str, ok: bool, miss: str) -> None:
        right_total = checks.setdefault(name, [0, 0])
        right_total[0] += ok
        right_total[1] += 1
        if not ok:
            misses.append(miss)

    bids = {b.vendor_id: b for b in output.result.bids}
    for vendor, want in expected["bids"].items():
        bid = bids.get(vendor)
        for field in (f for f in FIELDS if f in want):
            got = getattr(bid, field, None)
            check("fields", got == want[field], f"{vendor} {field}: expected {want[field]}, got {got}")
        for name, status in want["scope"].items():
            got = bid.scope.get(name) if bid else None
            check("scope", got == status, f"{vendor} {name}: expected {status}, got {got}")
        for model in want.get("model_numbers", []):
            got = bid.model_numbers if bid else []
            check("model_numbers", any(_alnum(model) in _alnum(g) for g in got),
                  f"{vendor} model number {model} not found; got {got}")
        if "quoted_adders" in want:
            got = bid.quoted_adders if bid else {}
            check("item_prices", got == want["quoted_adders"], f"{vendor} prices for excluded items: expected "
                  f"{want['quoted_adders']}, got {got}")
        flagged = set(bid.risky_terms) if bid else set()
        allowed = set()
        for kind in want["risky_terms"]:
            kinds = [kind] if isinstance(kind, str) else kind
            allowed.update(kinds)
            check("risky_terms", bool(flagged & set(kinds)), f"{vendor} risky term not flagged: {kind}")
        for kind in sorted(flagged - allowed):  # counted, so over-flagging can't look like a perfect score
            check("risky_terms_extra", False, f"{vendor} flagged a term the key doesn't call risky: {kind}")

    changes = {c.vendor_id: c for c in output.result.revisions}
    for vendor, want in expected.get("revisions", {}).items():
        change = changes.get(vendor)
        got = change.price_change if change else None
        check("revisions", got == want["price_change"], f"{vendor} revision price change: expected "
              f"{want['price_change']}, got {got}")
        found = set(change.scope_changes) if change else set()
        for name in want["scope_changes"]:
            check("revisions", name in found, f"{vendor} revision scope change missed: {name}")
        for name in sorted(found - set(want["scope_changes"])):
            check("revisions", False, f"{vendor} revision reports a change that didn't happen: "
                  f"{name} {change.scope_changes[name]}")

    got, want = output.result.recommended_vendor_id, expected["recommended_vendor_id"]
    check("recommendation", got in want if isinstance(want, list) else got == want,
          f"recommended {got}, expected {want}")
    if "needs_human" in expected:
        check("handoff", output.needs_human == expected["needs_human"],
              f"needs_human {output.needs_human}, expected {expected['needs_human']} ({output.human_reason})")
    for finding in output.findings:
        for ev in finding.evidence:
            check("quotes_verified", ev.verified, f"quote not found in {ev.doc_id}: {ev.quote!r}")
    return checks, misses


def main(folders: list[str]) -> dict[str, list[int]]:
    """Run and score each case folder, print the results, and return {check: [right, total]}."""
    totals: dict[str, list[int]] = {"ran": [0, 0]}
    for folder in map(Path, folders):
        totals["ran"][1] += 1
        try:
            output = run(Input.model_validate_json((folder / "input.json").read_text()))
        except Exception as error:  # e.g. the free tier's daily limit: report it, count it, go on
            print(f"\n{folder}: FAILED TO RUN: {str(error)[:300]}")
            continue
        totals["ran"][0] += 1
        checks, misses = score(output, json.loads((folder / "expected.json").read_text()))
        print(f"\n{folder}: {output.model}, {output.time_seconds}s, ${output.cost_usd} (paid-tier "
              f"equivalent), needs_human={output.needs_human}")
        for note in output.result.self_corrections:
            print(f"  SELF-CORRECTED {note}")
        for name, (right, total) in checks.items():
            print(f"  {name:16} {right}/{total}")
            totals.setdefault(name, [0, 0])
            totals[name][0] += right
            totals[name][1] += total
        for miss in misses:
            print(f"  MISS {miss}")
    right, total = (sum(t[i] for name, t in totals.items() if name != "ran") for i in (0, 1))
    ran, cases = totals["ran"]
    print(f"\nCases run: {ran}/{cases}" + (" (the overall score below leaves out the cases that failed to run)"
                                           if ran < cases else ""))
    print(f"Overall: {right}/{total} checks right ({right / max(total, 1):.0%})")
    quotes = totals.get("quotes_verified", [0, 0])
    print(f"Quotes found in the bids: {quotes[0]}/{quotes[1]} "
          f"(any that weren't were flagged for a person, never passed off as true)")
    return totals


if __name__ == "__main__":
    totals = main(sys.argv[1:])
    sys.exit(0 if totals["ran"][0] == totals["ran"][1] else 1)
