"""Delivery Risk Checker (owner: Aditi).

Compares expected arrival ranges with the schedule's need-by dates and ranks late items.
This first version uses plain date math (no AI model, no cost).
Run: python -m agents.delivery_risk.agent path/to/input.json

CSV formats:
  schedule: item_id,need_by_date
  orders:   po_id,item_id,vendor_id,order_date,lead_time_weeks_min,lead_time_weeks_max
Dates are YYYY-MM-DD.
"""

import csv
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from shared.documents import load
from shared.proof import verify
from shared.schemas import AgentOutput, Evidence, Finding, build_output

Risk = Literal["high", "medium", "low", "unknown"]


class Input(BaseModel):
    project_id: str = "alpha"
    schedule_path: str
    orders_path: str


class RiskItem(BaseModel):
    item_id: str
    po_id: str
    vendor_id: str
    need_by: date | None
    arrival_earliest: date | None
    arrival_latest: date | None
    days_late: int | None  # latest arrival minus need-by date; positive means late
    risk: Risk
    action: str


class Result(BaseModel):
    items: list[RiskItem]  # highest risk first


ACTIONS = {
    "high": "Expedite with the vendor or find an alternative product",
    "medium": "Confirm the delivery date with the vendor and prepare a fallback",
    "low": "Monitor",
    "unknown": "Ask the vendor for a lead time",
}

# TODO (Aditi): use the bid leveler's chosen vendor and lead-time ranges from cited reports.


def _date(value: str | None) -> date | None:
    """Parse YYYY-MM-DD; blank or malformed values become None (treated as unknown)."""
    try:
        return date.fromisoformat(value.strip()) if value and value.strip() else None
    except ValueError:
        return None


def _weeks(value: str | None) -> float | None:
    try:
        return float(value) if value and value.strip() else None
    except ValueError:
        return None


def run(inp: Input) -> AgentOutput[Result]:
    started = time.perf_counter()
    schedule_doc, orders_doc = load(inp.schedule_path, "SCHEDULE"), load(inp.orders_path, "ORDERS")
    schedule = {}  # item_id -> (need_by, line number)
    reader = csv.DictReader(schedule_doc.pages)
    for row in reader:
        schedule[row["item_id"]] = (_date(row["need_by_date"]), reader.line_num)

    items, findings = [], []
    ordered_items = set()
    reader = csv.DictReader(orders_doc.pages)
    for row in reader:
        line = reader.line_num
        ordered_items.add(row["item_id"])
        need_by, schedule_line = schedule.get(row["item_id"], (None, None))
        ordered = _date(row["order_date"])
        low, high = _weeks(row["lead_time_weeks_min"]), _weeks(row["lead_time_weeks_max"])
        earliest = ordered + timedelta(weeks=low) if ordered and low is not None else None
        latest = ordered + timedelta(weeks=high) if ordered and high is not None else None

        if need_by is None or earliest is None or latest is None:
            risk, days_late = "unknown", None
        else:
            days_late = (latest - need_by).days
            risk = "high" if earliest > need_by else "medium" if latest > need_by else "low"

        items.append(RiskItem(
            item_id=row["item_id"], po_id=row["po_id"], vendor_id=row["vendor_id"], need_by=need_by,
            arrival_earliest=earliest, arrival_latest=latest, days_late=days_late, risk=risk,
            action=ACTIONS[risk],
        ))
        evidence = [Evidence(doc_id="ORDERS", file=orders_doc.path.name, page=line, quote=orders_doc.pages[line - 1])]
        if schedule_line:
            evidence.append(Evidence(doc_id="SCHEDULE", file=schedule_doc.path.name, page=schedule_line,
                                     quote=schedule_doc.pages[schedule_line - 1]))
        findings.append(Finding(
            finding_id=f"F-{len(findings) + 1}",
            topic=f"delivery_{row['item_id']}",
            status={"high": "deviates", "medium": "deviates", "low": "complies", "unknown": "missing"}[risk],
            expected=f"on site by {need_by}" if need_by else None,
            found=f"arrives {earliest} to {latest}" if earliest else None,
            explanation=f"Risk {risk}: {ACTIONS[risk]}",
            confidence=1.0 if risk != "unknown" else 0.5,
            needs_human=risk == "high",
            evidence=evidence,
        ))

    # Scheduled items with no purchase order at all: nothing is on its way, so flag them.
    for item_id, (need_by, schedule_line) in schedule.items():
        if item_id in ordered_items:
            continue
        items.append(RiskItem(
            item_id=item_id, po_id="NONE", vendor_id="NONE", need_by=need_by, arrival_earliest=None,
            arrival_latest=None, days_late=None, risk="unknown", action="No purchase order found: place the order or confirm one exists",
        ))
        findings.append(Finding(
            finding_id=f"F-{len(findings) + 1}",
            topic=f"delivery_{item_id}",
            status="missing",
            expected=f"on site by {need_by}" if need_by else None,
            found="no purchase order in orders file",
            explanation="Item is on the schedule but has no order, so no delivery is expected.",
            confidence=0.5,
            needs_human=True,
            evidence=[Evidence(doc_id="SCHEDULE", file=schedule_doc.path.name, page=schedule_line,
                               quote=schedule_doc.pages[schedule_line - 1])],
        ))

    order = {"high": 0, "unknown": 1, "medium": 2, "low": 3}
    items.sort(key=lambda i: (order[i.risk], -(i.days_late or 0)))
    findings = verify(findings, {"SCHEDULE": schedule_doc, "ORDERS": orders_doc})
    return build_output("delivery_risk", inp.project_id, "ALL", findings, Result(items=items), started)


if __name__ == "__main__":
    output = run(Input.model_validate_json(Path(sys.argv[1]).read_text()))
    print(output.model_dump_json(indent=2))
