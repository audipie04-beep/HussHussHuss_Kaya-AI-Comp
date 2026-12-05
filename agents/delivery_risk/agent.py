"""Delivery Risk Checker (owner: Aditi).

Compares expected arrival ranges with the schedule's need-by dates and ranks late items.
This first version uses plain date math (no AI model, no cost).
Run: python -m agents.delivery_risk.agent path/to/input.json

CSV formats:
  schedule: item_id,need_by_date
  orders:   po_id,item_id,vendor_id,order_date,lead_time_weeks_min,lead_time_weeks_max
Optional orders columns: received_date (blank = not received yet) and status ("cancelled" rows are ignored).
Dates are YYYY-MM-DD. Lead times are in weeks ("12", "12 weeks" or "90 days" are all understood).
"""

import csv
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from shared.documents import Document
from shared.proof import verify
from shared.schemas import AgentOutput, Evidence, Finding, build_output

Risk = Literal["high", "medium", "low", "unknown"]


class Input(BaseModel):
    project_id: str = "alpha"
    schedule_path: str
    orders_path: str
    today: date | None = None  # defaults to the real date; set it to rerun a past/future situation
    buffer_days: int = Field(14, ge=0)  # arriving within this many days of need-by counts as medium risk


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
    received_date: date | None = None


class Result(BaseModel):
    items: list[RiskItem]  # highest risk first
    worst_risk_by_item: dict[str, Risk] = {}  # one answer per item when it has several POs


ACTIONS = {
    "high": "Expedite with the vendor or find an alternative product",
    "medium": "Confirm the delivery date with the vendor and prepare a fallback",
    "low": "Monitor",
    "unknown": "Ask the vendor for a lead time",
}

# TODO (Aditi): use the bid leveler's chosen vendor and lead-time ranges from cited reports.


def _read_text(path: Path) -> str:
    """Read a CSV saved by Excel: UTF-8 (with or without BOM), UTF-16 or Windows-1252."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _load_csv(path: str, doc_id: str) -> Document:
    path = Path(path)
    return Document(doc_id, path, _read_text(path).splitlines())


def _parse_date(value: str | None) -> tuple[date | None, str | None]:
    """Return (date, problem). problem is None, "blank" or "invalid" (not YYYY-MM-DD)."""
    if not value or not value.strip():
        return None, "blank"
    try:
        return date.fromisoformat(value.strip()), None
    except ValueError:
        return None, "invalid"


CANCELLED = {"cancelled", "canceled", "void", "closed-cancelled"}
MAX_WEEKS = 520  # 10 years: anything bigger is a typo, not a lead time
_WEEKS = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(w|wk|wks|week|weeks|d|day|days)?\s*$", re.IGNORECASE)


def _parse_weeks(value: str | None) -> tuple[float | None, str | None]:
    """Return (weeks, problem). Understands "12", "12 weeks", "90 days"; rejects negative or absurd values."""
    if not value or not value.strip():
        return None, "blank"
    match = _WEEKS.match(value)
    if not match:
        return None, "invalid"
    weeks = float(match.group(1))
    if (match.group(2) or "w").lower().startswith("d"):
        weeks /= 7
    return (weeks, None) if weeks <= MAX_WEEKS else (None, "invalid")


def _key(item_id: str | None) -> str:
    """Match item ids ignoring stray spaces and letter case."""
    return (item_id or "").strip().casefold()


def _check_columns(doc, needed: set[str]) -> None:
    header = next(csv.reader(doc.pages[:1]), [])
    missing = needed - {h.strip().lower() for h in header}
    if missing:
        raise ValueError(f"{doc.path.name} is missing column(s): {', '.join(sorted(missing))}")


def run(inp: Input) -> AgentOutput[Result]:
    started = time.perf_counter()
    schedule_doc, orders_doc = _load_csv(inp.schedule_path, "SCHEDULE"), _load_csv(inp.orders_path, "ORDERS")
    _check_columns(schedule_doc, {"item_id", "need_by_date"})
    _check_columns(orders_doc, {"po_id", "item_id", "vendor_id", "order_date",
                                "lead_time_weeks_min", "lead_time_weeks_max"})
    schedule = {}  # item key -> (item_id, need_by, line number, date problem)
    duplicates = []  # (item_id, line) for items listed twice in the schedule
    reader = csv.DictReader(schedule_doc.pages)
    reader.fieldnames = [h.strip().lower() for h in reader.fieldnames or []]
    for row in reader:
        if not (row["item_id"] or "").strip():
            continue
        key = _key(row["item_id"])
        need, need_problem = _parse_date(row["need_by_date"])
        if key in schedule:
            duplicates.append((row["item_id"].strip(), reader.line_num))
            old = schedule[key]
            if old[1] is not None and (need is None or old[1] <= need):
                continue  # keep the earlier (stricter) need-by date
        schedule[key] = (row["item_id"].strip(), need, reader.line_num, need_problem)

    items, findings = [], []
    ordered_items = set()
    po_lines, duplicate_pos = {}, []  # the same po_id twice usually means a revised or repeated row
    today = inp.today or date.today()
    buffer = timedelta(days=inp.buffer_days)
    reader = csv.DictReader(orders_doc.pages)
    reader.fieldnames = [h.strip().lower() for h in reader.fieldnames or []]
    has_received = "received_date" in reader.fieldnames
    for row in reader:
        line = reader.line_num
        if (row.get("status") or "").strip().lower() in CANCELLED:
            continue  # a cancelled PO delivers nothing
        ordered_items.add(_key(row["item_id"]))
        _, need_by, schedule_line, need_problem = schedule.get(_key(row["item_id"]), (None, None, None, "not in schedule"))
        if po_lines.setdefault(row["po_id"].strip(), line) != line:
            duplicate_pos.append((row["po_id"].strip(), line))
        ordered, order_problem = _parse_date(row["order_date"])
        low, low_problem = _parse_weeks(row["lead_time_weeks_min"])
        high, high_problem = _parse_weeks(row["lead_time_weeks_max"])
        received, received_problem = _parse_date(row.get("received_date")) if has_received else (None, "blank")
        one_sided = False
        if low is None and high is not None and low_problem == "blank":
            low, one_sided = high, True  # vendor quoted a single number: use it for both ends
        elif high is None and low is not None and high_problem == "blank":
            high, one_sided = low, True
        assumed_today = False
        if ordered is None and order_problem == "blank" and low is not None and high is not None:
            ordered, order_problem, assumed_today = today, None, True  # not ordered yet: the clock starts today
        earliest = ordered + timedelta(weeks=low) if ordered and low is not None else None
        latest = ordered + timedelta(weeks=high) if ordered and high is not None else None

        bad_range = low is not None and high is not None and low > high
        reasons, fix_data = [], bad_range  # fix_data: the file itself looks wrong (not just waiting on a vendor)
        if bad_range:
            reasons.append("lead time minimum is larger than maximum")
        for label, problem in (("need-by date", need_problem), ("order date", order_problem),
                               ("lead time minimum", low_problem if low is None else None),
                               ("lead time maximum", high_problem if high is None else None),
                               ("received date", received_problem if received_problem == "invalid" else None)):
            if problem == "not in schedule":
                reasons.append("item is not in the schedule")
            elif problem == "invalid":
                reasons.append(f"{label} is not readable (dates need YYYY-MM-DD, e.g. 2027-03-01; lead times need weeks)")
                fix_data = True
            elif problem == "blank":
                reasons.append(f"{label} is blank")

        note = ""
        if received is not None and need_by is not None:  # already delivered
            days_late = (received - need_by).days
            risk = "high" if days_late > 0 else "low"
            earliest = latest = received
            action = "Delivered late: check the effect on the schedule" if days_late > 0 else "Delivered on time"
        elif bad_range or need_by is None or earliest is None or latest is None:
            risk, days_late = "unknown", None
            if fix_data:
                action = "Fix the input data, then run again"
            elif order_problem == "blank":
                action = "Confirm the order has been placed and add its order date"
            else:
                action = ACTIONS["unknown"]
        else:
            days_late = (latest - need_by).days
            overdue = has_received and latest < today  # past its latest date and not marked received
            effective_earliest = max(earliest, today) if has_received else earliest
            if overdue:
                risk, action = "high", f"Overdue: expected by {latest}, not received. Chase the vendor"
            elif effective_earliest > need_by:
                risk, action = "high", ACTIONS["high"]
            elif latest > need_by:
                risk, action = "medium", ACTIONS["medium"]
            elif latest > need_by - buffer:
                risk, action = "medium", "Little room for delay: confirm the delivery date with the vendor"
                note = f" Latest arrival is within {inp.buffer_days} days of the need-by date."
            else:
                risk, action = "low", ACTIONS["low"]
        if assumed_today and risk != "unknown":
            note += f" Order date was blank, so the order was assumed to be placed today ({today})."
        if one_sided and risk != "unknown":
            note += " Only one lead-time value was given, so it was used for both ends."

        items.append(RiskItem(
            item_id=row["item_id"], po_id=row["po_id"], vendor_id=row["vendor_id"], need_by=need_by,
            arrival_earliest=earliest, arrival_latest=latest, days_late=days_late, risk=risk,
            action=action, received_date=received,
        ))
        evidence = [Evidence(doc_id="ORDERS", file=orders_doc.path.name, page=line, quote=orders_doc.pages[line - 1])]
        if schedule_line:
            evidence.append(Evidence(doc_id="SCHEDULE", file=schedule_doc.path.name, page=schedule_line,
                                     quote=schedule_doc.pages[schedule_line - 1]))
        findings.append(Finding(
            finding_id=f"F-{len(findings) + 1}",
            topic=f"delivery_{row['item_id']}",
            status="unclear" if fix_data else {"high": "deviates", "medium": "deviates", "low": "complies", "unknown": "missing"}[risk],
            expected=f"on site by {need_by}" if need_by else None,
            found=(f"received {received}" if received and need_by else f"arrives {earliest} to {latest}" if earliest else None),
            explanation=(f"Cannot judge delivery: {'; '.join(reasons)}. {action}." if risk == "unknown"
                         else f"Risk {risk}: {action}.{note}"),
            confidence=0.5 if risk == "unknown" else 0.6 if one_sided else 0.8 if assumed_today else 1.0,
            needs_human=risk == "high" or fix_data or one_sided,
            evidence=evidence,
        ))

    # Scheduled items with no purchase order at all: nothing is on its way, so flag them.
    for key, (item_id, need_by, schedule_line, _) in schedule.items():
        if key in ordered_items:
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

    for po_id, line in duplicate_pos:
        findings.append(Finding(
            finding_id=f"F-{len(findings) + 1}",
            topic=f"duplicate_po_{po_id}",
            status="unclear",
            explanation="This PO number appears more than once (revision or repeated row?); both rows were assessed.",
            confidence=0.5,
            needs_human=True,
            evidence=[Evidence(doc_id="ORDERS", file=orders_doc.path.name, page=line, quote=orders_doc.pages[line - 1])],
        ))

    for item_id, line in duplicates:
        findings.append(Finding(
            finding_id=f"F-{len(findings) + 1}",
            topic=f"duplicate_schedule_{item_id}",
            status="unclear",
            explanation="Item appears more than once in the schedule; the earlier need-by date was used.",
            confidence=0.5,
            needs_human=True,
            evidence=[Evidence(doc_id="SCHEDULE", file=schedule_doc.path.name, page=line,
                               quote=schedule_doc.pages[line - 1])],
        ))

    order = {"high": 0, "unknown": 1, "medium": 2, "low": 3}
    items.sort(key=lambda i: (order[i.risk], -(i.days_late or 0)))
    worst, shown_as = {}, {}
    for i in items:  # sorted worst first, so the first row seen for an item is its worst
        shown_as.setdefault(_key(i.item_id), i.item_id.strip())
        worst.setdefault(shown_as[_key(i.item_id)], i.risk)
    findings = verify(findings, {"SCHEDULE": schedule_doc, "ORDERS": orders_doc})
    return build_output("delivery_risk", inp.project_id, "ALL", findings, Result(items=items, worst_risk_by_item=worst), started)


if __name__ == "__main__":
    output = run(Input.model_validate_json(Path(sys.argv[1]).read_text()))
    print(output.model_dump_json(indent=2))
