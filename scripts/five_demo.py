"""Build highlights/five_agents/index.html: all five agents on case 5.

spec compliance -> bid leveler -> delivery risk -> product discovery + clarification drafter.
Uses the saved live outputs in highlights/loop_out/ (written by scripts/loop.py) and re-runs the delivery agent
(date math, no model) for the schedule's need-by date and for labeled what-if dates.
Run from the repo root with PYTHONPATH=. :  python scripts/five_demo.py
"""

import json
import re
from datetime import date, timedelta
from pathlib import Path

from agents.delivery_risk.agent import Bid, Input, run as run_delivery
from shared.documents import load
from shared.proof import _normalize

HERE = Path(__file__).parent
OUT = Path("highlights/loop_out")
CASE = Path("data/bids/case_05")
DEST = Path("highlights/five_agents/index.html")
VENDORS = ["V-A", "V-B", "V-C"]
TODAY = date(2026, 12, 5)
DATASHEETS_EXCLUDED = ["data/datasheets/vendor_a.pdf", "data/datasheets/vendor_b.pdf", "data/datasheets/vendor_c.pdf"]
LABELS = {"ul_standard": "UL standard", "ansi_standard": "ANSI standard", "main_bus_ampacity": "Main bus ampacity",
          "lead_time": "Lead time", "delivery_timing": "Lead time", "metering_and_communications": "Metering & communications",
          "metering_communications": "Metering & communications", "system_voltage": "System voltage",
          "short_circuit_rating": "Short-circuit rating", "arc_flash_maintenance_switch": "Arc-flash maintenance switch",
          "startup_testing": "Startup & testing", "spare_parts": "Spare parts"}


def label(topic: str) -> str:
    return LABELS.get(topic, topic.replace("_", " ").capitalize())


def ev(e: dict) -> dict:
    return {"file": e["file"], "page": e.get("page"), "quote": e["quote"], "verified": e.get("verified", False)}


def counts(out: dict) -> dict:
    evs = [e for f in out["findings"] for e in f["evidence"]]
    return {"verified": sum(e["verified"] for e in evs), "total": len(evs)}


# ---------- agent 1: spec compliance ----------
specs = {v: json.loads((OUT / f"spec_{v}.json").read_text()) for v in VENDORS}
def spec_quote(f):
    return next((e for e in f["evidence"] if e["file"] == "spec.pdf"), None)


# Line requirements up across vendors by the spec sentence they quote (topic names vary per run).
# A sentence that holds two requirements in some run (UL and ANSI) is split by topic.
shared_quote = set()
for v in VENDORS:
    quotes = [_normalize(q["quote"]) for f in specs[v]["findings"] if (q := spec_quote(f))]
    shared_quote |= {q for q in quotes if quotes.count(q) > 1}
rows, by_key = [], {}
for v in VENDORS:
    for f in specs[v]["findings"]:
        spec_ev = spec_quote(f)
        key = _normalize(spec_ev["quote"]) if spec_ev else f["topic"]
        if key in shared_quote:
            key += "|" + f["topic"]
        assert v not in by_key.get(key, {}).get("cells", {}), f"two {v} findings for one row: {key}"
        if key not in by_key:
            by_key[key] = {"topic": f["topic"], "label": label(f["topic"]), "expected": f.get("expected"),
                           "spec": ev(spec_ev) if spec_ev else None, "cells": {}}
            rows.append(by_key[key])
        by_key[key]["cells"][v] = {
            "status": f["status"], "found": f.get("found"), "explanation": f["explanation"],
            "evidence": [ev(e) for e in f["evidence"] if e["file"] != "spec.pdf"],
            "topic": f["topic"]}
spec_vendors = {v: {"verdict": s["result"]["verdict"], "summary": s["result"]["summary"],
                    "counts": {k: s["result"][k] for k in ("complies", "deviates", "missing", "unclear")},
                    "time": s["time_seconds"], "quotes": counts(s), "checked": len(s["findings"]),
                    "gaps": [{"topic": label(g["topic"]), "question": g["question"], "priority": g["priority"]}
                             for g in s["result"]["gaps"]]} for v, s in specs.items()}
print("spec rows:", len(rows), "| per vendor:", {v: len(specs[v]["findings"]) for v in VENDORS})
for r in rows:
    if len(r["cells"]) < 3:
        print("   not in every run:", r["topic"], sorted(r["cells"]))

# ---------- agent 2: bid leveler ----------
lev = json.loads((OUT / "leveler_case_05.json").read_text())
case_input = json.loads((CASE / "input.json").read_text())
names = {}
for b in case_input["bids"]:
    lines = [l.strip() for l in Path(b["path"]).read_text().splitlines() if l.strip()]
    names[b["vendor_id"]] = lines[2].title()  # the company name line after the two "synthetic" lines
finding = {f["topic"]: f for f in lev["findings"]}
bids = []
for b in lev["result"]["bids"]:
    v = b["vendor_id"]
    scope = []
    for item, status in b["scope"].items():
        f = finding.get(f"{v}/{item}", {})
        if item in b["quoted_adders"]:
            kind, amount = "adder", b["quoted_adders"][item]
        elif item in b["estimates"]:
            kind, amount = "estimate", b["estimates"][item]
        else:
            kind, amount = status, None
        scope.append({"item": item, "label": label(item), "kind": kind, "status": status, "amount": amount,
                      "source": b["estimate_sources"].get(item), "explanation": f.get("explanation"),
                      "evidence": [ev(e) for e in f.get("evidence", [])]})
    price = finding.get(f"{v}/price", {})
    bids.append({"id": v, "name": names[v], "base": b["base_price"], "leveled": b["leveled_price"],
                 "low": b["leveled_price_low"], "high": b["leveled_price_high"],
                 "adders": sum(b["quoted_adders"].values()), "estimates": sum(b["estimates"].values()),
                 "spec": b["spec_verdict"], "models": b["model_numbers"], "validity": b["validity_days"],
                 "lead": [b["lead_time_weeks_min"], b["lead_time_weeks_max"]], "risky": b["risky_terms"],
                 "scope": scope, "price_evidence": [ev(e) for e in price.get("evidence", [])]})

# The leveler joins its reasons with "; " and some reasons contain "; " themselves: rejoin the
# pieces that start lowercase onto the reason before them.
parts = []
for part in lev["human_reason"].split("; "):
    if parts and part[:1].islower():
        parts[-1] += "; " + part
    else:
        parts.append(part)
parts = [re.sub(r"\s*Check: \w+\.?$", "", p).rstrip(".") + "." for p in parts]
mismatch = [p for p in parts if "doesn't appear in the datasheets" in p]
leveler = {"bids": bids, "reasons": lev["result"]["reasons"], "human": parts, "needs_human": lev["needs_human"],
           "leader": lev["result"]["recommended_vendor_id"], "time": lev["time_seconds"], "quotes": counts(lev),
           "model": lev["model"], "models_match": not mismatch,
           "emails": [{"vendor": q["vendor_id"], "affects": q["affects_recommendation"], "email": q["email"]}
                      for q in lev["result"]["questions"]]}

# ---------- agent 3: delivery risk (no model: run it here for each need-by date) ----------
paths = {f"BID-{b['vendor_id']}-R{b.get('revision', 0)}": b["path"] for b in case_input["bids"]}
delivery_bids = []
for b in lev["result"]["bids"]:
    lead = finding[f"{b['vendor_id']}/lead_time"]["evidence"][0]
    delivery_bids.append(Bid(vendor_id=b["vendor_id"], path=paths[lead["doc_id"]],
                             lead_time_weeks_min=b["lead_time_weeks_min"], lead_time_weeks_max=b["lead_time_weeks_max"],
                             lead_time_quote=lead["quote"], leveled_price=b["leveled_price"],
                             spec_verdict=b["spec_verdict"]))
schedule_line = next(l for l in Path("data/schedule/schedule.csv").read_text().splitlines() if l.startswith(lev["item_id"]))
real_need = date.fromisoformat(schedule_line.split(",")[1])
needs = [real_need] + [date(2027, 4, 1) + timedelta(weeks=2 * i) for i in range(13)]
runs = []
for need in needs:
    if need == real_need:
        schedule = "data/schedule/schedule.csv"
    else:
        schedule = str(OUT / f"whatif_{need}.csv")
        Path(schedule).write_text(f"item_id,need_by_date\n{lev['item_id']},{need}\n")
    out = json.loads(run_delivery(Input(schedule_path=schedule, item_id=lev["item_id"], bids=delivery_bids,
                                        recommended_vendor_id=lev["result"]["recommended_vendor_id"],
                                        order_date=TODAY, today=TODAY)).model_dump_json())
    choice = next(f for f in out["findings"] if f["topic"] == "delivery_choice")
    runs.append({"need_by": str(need), "real": need == real_need, "bids": out["result"]["bids"],
                 "faster": out["result"]["faster_alternatives"], "needs_human": out["needs_human"],
                 "choice": {"status": choice["status"], "text": choice["explanation"]},
                 "quotes": counts(out), "time": out["time_seconds"],
                 "evidence": {f["topic"].split("/")[0]: [ev(e) for e in f["evidence"]]
                              for f in out["findings"] if f["topic"].endswith("/delivery")}})
print("delivery runs:", [(r["need_by"], r["choice"]["status"], r["faster"]) for r in runs])

# ---------- agent 4: product discovery ----------
disc = json.loads((OUT / "discovery_case_05.json").read_text())
failing = [v for v in VENDORS if specs[v]["result"]["verdict"] == "fails"]
real_bids = runs[0]["bids"]
GAP = re.compile(r"^(?P<topic>\w+) \((?P<status>[^)]+)\)$")
alternatives = []
for a in disc["result"]["alternatives"]:
    gaps = []
    for g in a["gaps"]:
        m = GAP.match(g)
        status = m["status"] if m["status"] in ("deviates", "missing", "unclear") else "unknown"
        gaps.append({"topic": m["topic"], "label": label(m["topic"]), "status": status,
                     "note": None if status != "unknown" else m["status"]})
    alternatives.append({k: a[k] for k in ("product_id", "file", "manufacturer", "model", "match", "spec_verdict",
                                           "complies", "deviates", "missing", "unclear", "timing_status")}
                        | {"gaps": gaps, "evidence": [ev(e) for e in a["evidence"]]})
# Optional: a second spec run on ABB (python scripts/loop.py recheck abb_reliagear_lv_sg).
abb_rerun = None
recheck = OUT / "spec_recheck_abb_reliagear_lv_sg.json"
if recheck.exists():
    r = json.loads(recheck.read_text())
    abb_doc = load("data/datasheets/real/abb_reliagear_lv_sg.pdf")
    abb_rerun = {"verdict": r["result"]["verdict"],
                 "warranty": next((f["status"] for f in r["findings"] if f["topic"] == "warranty"), None),
                 "warranty_lines": [{"file": abb_doc.path.name, "page": i + 1, "quote": line.strip(), "verified": True}
                                    for i, page in enumerate(abb_doc.pages) for line in page.splitlines()
                                    if re.search(r"warrant", line, re.I)]}
catalog = sorted(p.name for p in Path("data/datasheets").rglob("*.pdf") if p.parent.name != "datasheets")
discovery = {"reason": disc["result"]["reason"], "failing": failing,
             "late": [{"id": b["vendor_id"], "days": b["days_late"]} for b in real_bids],
             "catalog": catalog, "excluded": [Path(p).name for p in sorted(DATASHEETS_EXCLUDED)],
             "alternatives": alternatives, "summary": disc["result"]["summary"], "time": disc["time_seconds"],
             "quotes": counts(disc), "needs_human": disc["needs_human"], "human_reason": disc["human_reason"],
             "abb_rerun": abb_rerun}
print("discovery:", [(a["product_id"], a["match"], a["spec_verdict"]) for a in alternatives], "| rerun:", discovery["abb_rerun"])

# ---------- agent 5: clarification drafter (no model) ----------
drafts = json.loads((OUT / "drafts_case_05.json").read_text())
SOURCE = {"spec_compliance": 1, "bid_leveler": 2, "delivery_risk": 3}
drafter = {"time": drafts["time_seconds"], "summary": drafts["result"]["summary"],
           "questions": [{"vendor": q["vendor_id"], "priority": q["priority"], "topic": label(q["topic"]),
                          "status": q["status"], "source": SOURCE[q["source_agent"]], "question": q["question"],
                          "blocks": q["blocks"].replace("_", " "), "citations": [ev(c) for c in q["citations"]]}
                         for q in drafts["result"]["questions"]],
           "emails": [{"vendor": e["vendor_id"], "subject": e["subject"], "body": e["body"]} for e in drafts["result"]["emails"]]}
print("drafter:", len(drafter["questions"]), "questions,", len(drafter["emails"]), "emails")

DATA = {
    "item": lev["item_id"], "case": "case_05", "today": str(TODAY), "order_date": str(TODAY),
    "vendors": [{"id": v, "name": names[v]} for v in VENDORS],
    "spec": {"rows": rows, "vendors": spec_vendors},
    "leveler": leveler,
    "delivery": {"runs": runs, "buffer_days": 14, "schedule_line": schedule_line},
    "discovery": discovery,
    "drafter": drafter,
}
total = (sum(s["quotes"]["total"] for s in spec_vendors.values()) + leveler["quotes"]["total"] + runs[0]["quotes"]["total"]
         + discovery["quotes"]["total"])
found = (sum(s["quotes"]["verified"] for s in spec_vendors.values()) + leveler["quotes"]["verified"] + runs[0]["quotes"]["verified"]
         + discovery["quotes"]["verified"])
DATA["totals"] = {"quotes_found": found, "quotes_total": total,
                  "model_time": round(sum(s["time"] for s in spec_vendors.values()) + leveler["time"] + discovery["time"], 1)}
print("totals:", DATA["totals"])

DEST.parent.mkdir(parents=True, exist_ok=True)
html = (HERE / "five_template.html").read_text().replace("__DATA__", json.dumps(DATA).replace("</", "<\\/"))
DEST.write_text(html)
print("wrote", DEST)
