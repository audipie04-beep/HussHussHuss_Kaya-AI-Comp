"""Spec compliance -> bid leveler -> delivery risk -> product discovery -> clarification drafter.

Run from the repo root with PYTHONPATH=. (outputs go to highlights/loop_out/, which git ignores):
    python scripts/loop.py spec                 spec agent on each vendor's datasheet (live model)
    python scripts/loop.py level case_05        bid leveler with the spec results (live model)
    python scripts/loop.py deliver case_05      delivery risk on the leveler's bids, against data/schedule/schedule.csv
                                         (no model), plus labeled what-if need-by dates
    python scripts/loop.py discover case_05     product discovery in the real OEM datasheets (data/datasheets/real),
                                         never the bidders' own; runs the spec agent on each (live model)
    python scripts/loop.py draft case_05        clarification drafter on all the outputs above (no model)
"""

import json
import sys
from datetime import date
from pathlib import Path

OUT = Path("highlights/loop_out")
OUT.mkdir(parents=True, exist_ok=True)
DATASHEETS = {"V-A": "data/datasheets/vendor_a.pdf", "V-B": "data/datasheets/vendor_b.pdf",
              "V-C": "data/datasheets/vendor_c.pdf"}
TODAY = date(2026, 12, 5)


def spec() -> None:
    from agents.spec_compliance.agent import Input, run

    for vendor, path in DATASHEETS.items():
        out = run(Input(item_id="SWGR-480V-01", vendor_id=vendor, spec_path="data/spec/spec.pdf", product_paths=[path]))
        (OUT / f"spec_{vendor}.json").write_text(out.model_dump_json(indent=2))
        ev = [e for f in out.findings for e in f.evidence]
        print(f"{vendor}: {out.result.verdict} | needs_human={out.needs_human} | quotes verified "
              f"{sum(e.verified for e in ev)}/{len(ev)} | {out.time_seconds}s ${out.cost_usd}")
        print(f"     {out.result.summary}")


def level(case: str) -> None:
    import agents.bid_leveler.agent as agent

    specs = {v: json.loads((OUT / f"spec_{v}.json").read_text()) for v in DATASHEETS}
    inp = agent.Input.model_validate_json(Path(f"data/bids/{case}/input.json").read_text())
    out = agent.run(inp.model_copy(update={
        "spec_verdicts": {v: s["result"]["verdict"] for v, s in specs.items()},
        "spec_questions": {v: [g["question"] for g in s["result"]["gaps"]] for v, s in specs.items()},
        "spec_documents": {v: [p] for v, p in DATASHEETS.items()}}))
    (OUT / f"leveler_{case}.json").write_text(out.model_dump_json(indent=2))
    r = out.result
    ev = [e for f in out.findings for e in f.evidence]
    print(f"recommended: {r.recommended_vendor_id} | needs_human: {out.needs_human} | quotes verified "
          f"{sum(e.verified for e in ev)}/{len(ev)} | {out.model} {out.time_seconds}s ${out.cost_usd}")
    print(f"why a person: {out.human_reason}")
    for b in sorted((b for b in r.bids if b.leveled_price), key=lambda b: b.leveled_price):
        print(f"   {b.vendor_id} rev{b.revision} {b.leveled_price:,.2f} spec={b.spec_verdict} "
              f"lead={b.lead_time_weeks_min}-{b.lead_time_weeks_max} wk models={b.model_numbers}")


def bids_from_leveler(case: str):
    """The delivery agent's bids, built from the leveler's input and output (what Amber would do)."""
    from agents.delivery_risk.agent import Bid

    lev = json.loads((OUT / f"leveler_{case}.json").read_text())
    paths = {f"BID-{b['vendor_id']}-R{b.get('revision', 0)}": b["path"]
             for b in json.loads(Path(f"data/bids/{case}/input.json").read_text())["bids"]}
    newest = {}
    for b in lev["result"]["bids"]:
        if b["vendor_id"] not in newest or b["revision"] > newest[b["vendor_id"]]["revision"]:
            newest[b["vendor_id"]] = b
    bids = []
    for vendor, b in newest.items():
        lead = next((f for f in lev["findings"] if f["topic"] == f"{vendor}/lead_time" and f["evidence"]), None)
        ev = lead["evidence"][0] if lead else None
        bids.append(Bid(vendor_id=vendor, path=paths[ev["doc_id"]] if ev else paths[f"BID-{vendor}-R{b['revision']}"],
                        lead_time_weeks_min=b["lead_time_weeks_min"], lead_time_weeks_max=b["lead_time_weeks_max"],
                        lead_time_quote=ev["quote"] if ev else None, leveled_price=b["leveled_price"],
                        spec_verdict=b["spec_verdict"]))
    return lev, bids


def deliver(case: str) -> None:
    from agents.delivery_risk.agent import Input, run

    lev, bids = bids_from_leveler(case)
    item = lev["item_id"]
    runs = {"schedule.csv in the repo": "data/schedule/schedule.csv"}
    for need in sys.argv[3:]:  # what-if need-by dates, written to a scratch schedule
        p = OUT / f"whatif_{need}.csv"
        p.write_text(f"item_id,need_by_date\n{item},{need}\n")
        runs[f"WHAT-IF need-by {need} (not in the data)"] = str(p)
    for label, schedule in runs.items():
        out = run(Input(schedule_path=schedule, item_id=item, bids=bids,
                        recommended_vendor_id=lev["result"]["recommended_vendor_id"], order_date=TODAY, today=TODAY))
        name = "delivery_" + case + ("" if schedule.startswith("data/") else "_" + Path(schedule).stem)
        (OUT / f"{name}.json").write_text(out.model_dump_json(indent=2))
        ev = [e for f in out.findings for e in f.evidence]
        print(f"\n### {label}: leader {out.result.leader_vendor_id}, faster alternatives {out.result.faster_alternatives}, "
              f"needs_human={out.needs_human}, quotes verified {sum(e.verified for e in ev)}/{len(ev)}, {out.time_seconds}s")
        for b in out.result.bids:
            print(f"   {b.vendor_id}: {b.risk:7} arrives {b.arrival_earliest}..{b.arrival_latest} vs need-by {b.need_by} "
                  f"(late {b.days_late} d, approval room {b.approval_weeks_room} wk)")
        choice = next((f for f in out.findings if f.topic == "delivery_choice"), None)
        if choice:
            print(f"   CHOICE [{choice.status}] {choice.explanation}")


def discover(case: str) -> None:
    """Search the catalog when a bid fails the spec or no bid arrives in time."""
    from agents.product_discovery.agent import Input, run

    specs = {v: json.loads((OUT / f"spec_{v}.json").read_text()) for v in DATASHEETS}
    delivery = json.loads((OUT / f"delivery_{case}.json").read_text())
    failing = [v for v, s in specs.items() if s["result"]["verdict"] == "fails"]
    late = all((b["days_late"] or 0) > 0 for b in delivery["result"]["bids"])
    reason = "both" if failing and late else "failed_spec" if failing else "too_late" if late else None
    print(f"failing spec: {failing} | every bid late: {late} -> reason {reason}")
    if reason is None:
        return print("nothing to search for")
    out = run(Input(item_id=delivery["item_id"], reason=reason, spec_path="data/spec/spec.pdf",
                    catalog_dir="data/datasheets", exclude_paths=list(DATASHEETS.values()),
                    order_date=str(TODAY), need_by_date=delivery["result"]["bids"][0]["need_by"]))
    (OUT / f"discovery_{case}.json").write_text(out.model_dump_json(indent=2))
    ev = [e for f in out.findings for e in f.evidence]
    r = out.result
    print(f"catalog {r.catalog_scanned} | checked {r.candidates_verified} | full {r.full_matches} partial "
          f"{r.partial_matches} none {r.no_matches} | recommended {r.recommended_product_id} | needs_human "
          f"{out.needs_human} | quotes verified {sum(e.verified for e in ev)}/{len(ev)} | {out.model} "
          f"{out.time_seconds}s ${out.cost_usd}")
    print(f"   {r.summary}")
    for a in r.alternatives:
        print(f"   {a.product_id}: {a.manufacturer} {a.model} | {a.match} | spec {a.spec_verdict} "
              f"({a.complies} ok, {a.deviates} dev, {a.missing} miss, {a.unclear} unclear) | timing {a.timing_status}")
        for g in a.gaps:
            print(f"        gap: {g}")


def vendor_names(case: str) -> dict[str, str]:
    """Company name from each bid file: the line after the two "synthetic" header lines."""
    names = {}
    for b in json.loads(Path(f"data/bids/{case}/input.json").read_text())["bids"]:
        lines = [l.strip() for l in Path(b["path"]).read_text().splitlines() if l.strip()]
        names[b["vendor_id"]] = lines[2].title()
    return names


def recheck(product_id: str) -> None:
    """Run the spec agent again on one catalog datasheet, to see whether its answer holds (optional)."""
    from agents.spec_compliance.agent import Input, run

    out = run(Input(item_id="SWGR-480V-01", vendor_id=product_id, spec_path="data/spec/spec.pdf",
                    product_paths=[f"data/datasheets/real/{product_id}.pdf"]))
    (OUT / f"spec_recheck_{product_id}.json").write_text(out.model_dump_json(indent=2))
    print(out.result.verdict, out.result.summary)


def draft(case: str) -> None:
    from agents.clarification_drafter.agent import Input, run

    out = run(Input(item_id="SWGR-480V-01", buyer_name="Procurement Team", response_due_date="2026-12-12",
                    spec_output_paths=[str(OUT / f"spec_{v}.json") for v in DATASHEETS],
                    bid_output_paths=[str(OUT / f"leveler_{case}.json")],
                    delivery_output_paths=[str(OUT / f"delivery_{case}.json")],
                    vendor_names=vendor_names(case)))
    (OUT / f"drafts_{case}.json").write_text(out.model_dump_json(indent=2))
    cites = [c for q in out.result.questions for c in q.citations]
    print(f"{out.result.summary} | needs_human {out.needs_human} | citations {len(cites)} "
          f"(all from verified quotes) | {out.time_seconds}s")
    for q in out.result.questions:
        print(f"   {q.vendor_id} [{q.priority:8}] {q.source_agent:15} {q.topic:28} {q.status}")
    print("\n" + out.result.emails[0].body if out.result.emails else "no emails")


if __name__ == "__main__":
    {"spec": spec, "level": level, "deliver": deliver, "discover": discover, "recheck": recheck, "draft": draft}[sys.argv[1]](*sys.argv[2:3])
