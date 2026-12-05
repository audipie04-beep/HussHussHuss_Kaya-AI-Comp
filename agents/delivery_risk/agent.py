"""Delivery Risk Checker (owner: Aditi).

Compares expected arrival ranges with the schedule's need-by dates and ranks late items.
This first version uses plain date math (no AI model, no cost).
Run: python -m agents.delivery_risk.agent path/to/input.json

It checks two things, together or alone:
  1. Purchase orders already placed (orders_path): will each one arrive by its need-by date?
  2. Bids for an item not ordered yet (item_id + bids, from the bid leveler): if the order were placed
     on order_date, would each vendor arrive in time? And is the bid the leveler ranks first one of
     the late ones while another bid would arrive in time?

CSV formats:
  schedule: item_id,need_by_date
  orders:   po_id,item_id,vendor_id,order_date,lead_time_weeks_min,lead_time_weeks_max
Optional orders columns: received_date (blank = not received yet) and status ("cancelled" rows are
ignored; "received" or "delivered" with no received_date asks for the date instead of chasing the vendor).
Dates are YYYY-MM-DD. Lead times are in weeks ("12", "12 weeks" or "90 days" are all understood).
Rows with every cell blank (Excel leaves these) are skipped.
"""

import csv
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from shared.documents import Document, load
from shared.proof import verify
from shared.schemas import AgentOutput, Evidence, Finding, build_output

Risk = Literal["high", "medium", "low", "unknown"]


class Bid(BaseModel):
    """One vendor's bid for an item that isn't ordered yet, as the bid leveler read it.

    From the bid leveler: vendor_id, lead_time_weeks_min/max, leveled_price and spec_verdict are in
    its result.bids; lead_time_quote is the quote of its "<vendor>/lead_time" finding; path is the
    bid file given to the leveler.
    """
    vendor_id: str
    path: str  # the bid document, so the lead-time quote can be checked
    lead_time_weeks_min: float | None = None
    lead_time_weeks_max: float | None = None
    lead_time_quote: str | None = None  # the bid's own words for the lead time
    leveled_price: float | None = None
    spec_verdict: str | None = None  # "fails" leaves the bid out of the comparison


class Input(BaseModel):
    project_id: str = "alpha"
    schedule_path: str
    orders_path: str | None = None  # purchase orders already placed
    item_id: str | None = None  # the item the bids are for
    bids: list[Bid] = []
    recommended_vendor_id: str | None = None  # the bid leveler's pick; if none, its cheapest bid that doesn't fail spec
    order_date: date | None = None  # when the order for the bids would be placed; defaults to today
    today: date | None = None  # defaults to the real date; set it to rerun a past/future situation
    buffer_days: int = Field(14, ge=0)  # arriving within this many days of need-by counts as medium risk

    @model_validator(mode="after")
    def _something_to_check(self):
        if self.bids and not (self.item_id or "").strip():
            raise ValueError("bids need item_id, to look up the need-by date")
        if not self.orders_path and not self.bids:
            raise ValueError("give orders_path, or item_id and bids")
        return self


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


class BidRisk(BaseModel):
    vendor_id: str
    need_by: date | None
    arrival_earliest: date | None  # if ordered on order_date
    arrival_latest: date | None
    days_late: int | None  # latest arrival minus need-by date; positive means late
    risk: Risk
    action: str
    counts_from_approval: bool = False  # the lead time starts at drawing approval, not at the order
    approval_weeks_room: float | None = None  # weeks approval can take before the latest arrival passes need-by


class Result(BaseModel):
    items: list[RiskItem]  # highest risk first
    worst_risk_by_item: dict[str, Risk] = {}  # one answer per item when it has several POs
    bids: list[BidRisk] = []  # in the order given
    leader_vendor_id: str | None = None  # the bid the comparison is about
    faster_alternatives: list[str] = []  # bids that don't fail spec and arrive in time when the leader may not


ACTIONS = {
    "high": "Expedite with the vendor or find an alternative product",
    "medium": "Confirm the delivery date with the vendor and prepare a fallback",
    "low": "Monitor",
    "unknown": "Ask the vendor for a lead time",
}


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
DELIVERED = {"received", "delivered"}
MAX_WEEKS = 520  # 10 years: anything bigger is a typo, not a lead time
_WEEKS = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(w|wk|wks|week|weeks|d|day|days)?\s*$", re.IGNORECASE)
# Lead times that start when drawings/submittals are approved or released, not when the order is placed.
_FROM_APPROVAL = re.compile(r"approv|submittal|release", re.IGNORECASE)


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


def _rate(earliest: date, latest: date, need_by: date, today: date, buffer_days: int,
          tracks_receipt: bool) -> tuple[Risk, str, str]:
    """Risk, action and note for an arrival range that hasn't happened yet. tracks_receipt: the
    orders file says what has been received, so an item past its latest date is overdue."""
    if tracks_receipt and latest < today:
        return "high", f"Overdue: expected by {latest}, not received. Chase the vendor", ""
    if (max(earliest, today) if tracks_receipt else earliest) > need_by:
        return "high", ACTIONS["high"], ""
    if latest > need_by:
        return "medium", ACTIONS["medium"], ""
    if latest > need_by - timedelta(days=buffer_days):
        return ("medium", "Little room for delay: confirm the delivery date with the vendor",
                f" Latest arrival is within {buffer_days} days of the need-by date.")
    return "low", ACTIONS["low"], ""


def _number_in(weeks: float, quote: str) -> bool:
    """True if the quote states this many weeks (or the same number of days)."""
    days = weeks * 7
    values = [weeks] + ([round(days)] if abs(days - round(days)) < 0.01 else [])
    return any(re.search(rf"(?<![\d.]){v:g}(?![\d.])", quote) for v in values)


def _names(vendors: list[str]) -> str:
    return vendors[0] if len(vendors) == 1 else ", ".join(vendors[:-1]) + " and " + vendors[-1]


def run(inp: Input) -> AgentOutput[Result]:
    started = time.perf_counter()
    schedule_doc = _load_csv(inp.schedule_path, "SCHEDULE")
    orders_doc = _load_csv(inp.orders_path, "ORDERS") if inp.orders_path else None
    _check_columns(schedule_doc, {"item_id", "need_by_date"})
    if orders_doc:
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
    reader = csv.DictReader(orders_doc.pages) if orders_doc else []
    if orders_doc:
        reader.fieldnames = [h.strip().lower() for h in reader.fieldnames or []]
    has_received = orders_doc is not None and "received_date" in reader.fieldnames
    for row in reader:
        line = reader.line_num
        cell = {k: (v or "").strip() if isinstance(v, str) or v is None else "" for k, v in row.items() if k}
        if not any(cell.values()):
            continue  # a row of empty cells, as Excel leaves after the data
        status = cell.get("status", "").lower()
        if status in CANCELLED:
            continue  # a cancelled PO delivers nothing
        item_id, po_id, vendor_id = cell.get("item_id", ""), cell.get("po_id", ""), cell.get("vendor_id", "")
        ordered_items.add(_key(item_id))
        _, need_by, schedule_line, need_problem = schedule.get(_key(item_id), (None, None, None, "not in schedule"))
        if po_lines.setdefault(po_id, line) != line:
            duplicate_pos.append((po_id, line))
        ordered, order_problem = _parse_date(cell.get("order_date"))
        low, low_problem = _parse_weeks(cell.get("lead_time_weeks_min"))
        high, high_problem = _parse_weeks(cell.get("lead_time_weeks_max"))
        received, received_problem = _parse_date(cell.get("received_date")) if has_received else (None, "blank")
        if received is not None and received > today:
            received, received_problem, impossible = None, "invalid", "received date is after today"
        elif received is not None and ordered is not None and received < ordered:
            received, received_problem, impossible = None, "invalid", "received date is before the order date"
        else:
            impossible = None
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
        marked_delivered = status in DELIVERED and received is None and received_problem == "blank"
        reasons, fix_data = [], bad_range or received_problem == "invalid"  # the file itself looks wrong
        if bad_range:
            reasons.append("lead time minimum is larger than maximum")
        if impossible:
            reasons.append(impossible)
        if marked_delivered:
            reasons.append(f'status is "{status}" but the received date is blank')
        for label, problem in (("need-by date", need_problem), ("order date", order_problem),
                               ("lead time minimum", low_problem if low is None else None),
                               ("lead time maximum", high_problem if high is None else None),
                               ("received date", received_problem if received_problem == "invalid" and not impossible else None)):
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
        elif fix_data or marked_delivered or need_by is None or earliest is None or latest is None:
            risk, days_late = "unknown", None
            if fix_data:
                action = "Fix the input data, then run again"
            elif marked_delivered:
                action = "Marked as delivered: add the received date to check it was on time"
            elif order_problem == "blank":
                action = "Confirm the order has been placed and add its order date"
            else:
                action = ACTIONS["unknown"]
        else:
            days_late = (latest - need_by).days
            risk, action, note = _rate(earliest, latest, need_by, today, inp.buffer_days, has_received)
        if assumed_today and risk != "unknown":
            note += f" Order date was blank, so the order was assumed to be placed today ({today})."
        if one_sided and risk != "unknown":
            note += " Only one lead-time value was given, so it was used for both ends."

        items.append(RiskItem(
            item_id=item_id, po_id=po_id, vendor_id=vendor_id, need_by=need_by,
            arrival_earliest=earliest, arrival_latest=latest, days_late=days_late, risk=risk,
            action=action, received_date=received,
        ))
        evidence = [Evidence(doc_id="ORDERS", file=orders_doc.path.name, page=line, quote=orders_doc.pages[line - 1])]
        if schedule_line:
            evidence.append(Evidence(doc_id="SCHEDULE", file=schedule_doc.path.name, page=schedule_line,
                                     quote=schedule_doc.pages[schedule_line - 1]))
        findings.append(Finding(
            finding_id=f"F-{len(findings) + 1}",
            topic=f"delivery_{item_id}",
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
    for key, (item_id, need_by, schedule_line, _) in schedule.items() if orders_doc else ():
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

    docs = {"SCHEDULE": schedule_doc}
    if orders_doc:
        docs["ORDERS"] = orders_doc
    bid_risks, leader, faster = _check_bids(inp, schedule, schedule_doc, today, findings, docs)

    order = {"high": 0, "unknown": 1, "medium": 2, "low": 3}
    items.sort(key=lambda i: (order[i.risk], -(i.days_late or 0)))
    worst, shown_as = {}, {}
    for i in items:  # sorted worst first, so the first row seen for an item is its worst
        shown_as.setdefault(_key(i.item_id), i.item_id.strip())
        worst.setdefault(shown_as[_key(i.item_id)], i.risk)
    findings = verify(findings, docs)
    result = Result(items=items, worst_risk_by_item=worst, bids=bid_risks, leader_vendor_id=leader,
                    faster_alternatives=faster)
    item = inp.item_id.strip() if inp.bids and not orders_doc else "ALL"
    return build_output("delivery_risk", inp.project_id, item, findings, result, started)


def _check_bids(inp: Input, schedule: dict, schedule_doc: Document, today: date, findings: list[Finding],
                docs: dict[str, Document]) -> tuple[list[BidRisk], str | None, list[str]]:
    """Rate each bid's arrival if ordered on inp.order_date, then compare the leader with the rest.
    Adds findings and bid documents in place; returns (bid risks, leader, faster alternatives)."""
    if not inp.bids:
        return [], None, []
    _, need_by, schedule_line, need_problem = schedule.get(_key(inp.item_id), (None, None, None, "not in schedule"))
    order_date = inp.order_date or today
    schedule_ev = ([Evidence(doc_id="SCHEDULE", file=schedule_doc.path.name, page=schedule_line,
                             quote=schedule_doc.pages[schedule_line - 1])] if schedule_line else [])
    rated, evidence_of = [], {}
    for bid in inp.bids:
        doc_id = f"BID-{bid.vendor_id}"
        docs[doc_id] = load(bid.path, doc_id=doc_id)
        quote = (bid.lead_time_quote or "").strip()
        low, high = bid.lead_time_weeks_min, bid.lead_time_weeks_max
        low, high = (low if low is not None else high), (high if high is not None else low)  # one number sets both
        evidence = ([Evidence(doc_id=doc_id, file=docs[doc_id].path.name, quote=quote)] if quote else []) + schedule_ev
        evidence_of[bid.vendor_id] = evidence
        from_approval = bool(_FROM_APPROVAL.search(quote))
        mismatch = high is not None and quote and not all(_number_in(n, quote) for n in {low, high})
        earliest = latest = days_late = room = None
        problem = None
        if need_by is None:
            problem = "the item is not in the schedule" if need_problem == "not in schedule" else f"its need-by date is {need_problem}"
        elif high is None:
            problem = "the bid gives no lead time"
        elif low > high or high > MAX_WEEKS or low < 0:
            problem = "the lead time range is not usable"
        if problem:
            risk, action, note = "unknown", ACTIONS["unknown"] if high is None and need_by else "Fix the input data, then run again", ""
        else:
            earliest, latest = order_date + timedelta(weeks=low), order_date + timedelta(weeks=high)
            days_late = (latest - need_by).days
            risk, action, note = _rate(earliest, latest, need_by, today, inp.buffer_days, tracks_receipt=False)
            if from_approval:
                room = max(0.0, round(-days_late / 7, 1))
                note += (" The bid counts its lead time from drawing approval, so these dates assume drawings are "
                         "approved the day the order is placed; each week approval takes moves delivery a week later. "
                         + (f"The schedule has room for {room:g} weeks of approval before the latest arrival "
                            "passes the need-by date." if room > 0 else "It is late even with no approval time."))
        rated.append((bid, BidRisk(vendor_id=bid.vendor_id, need_by=need_by, arrival_earliest=earliest,
                                   arrival_latest=latest, days_late=days_late, risk=risk, action=action,
                                   counts_from_approval=from_approval, approval_weeks_room=room)))
        weeks = f"{low:g} to {high:g} weeks" if high is not None and low != high else f"{high:g} weeks" if high is not None else None
        findings.append(Finding(
            finding_id=f"F-{len(findings) + 1}",
            topic=f"{bid.vendor_id}/delivery",
            status="unclear" if mismatch else {"high": "deviates", "medium": "deviates", "low": "complies", "unknown": "missing"}[risk],
            expected=f"on site by {need_by}" if need_by else None,
            found=f"arrives {earliest} to {latest} if ordered {order_date}" if earliest else None,
            explanation=(f"Cannot judge {bid.vendor_id}'s delivery: {problem}. {action}." if problem else
                         f"{bid.vendor_id} quotes {weeks}. Ordered on {order_date}, it arrives {earliest} to "
                         f"{latest}. Risk {risk}: {action}.{note}")
                        + (" The lead time numbers are not in the quoted text; check the bid." if mismatch else ""),
            confidence=0.5 if risk == "unknown" or mismatch else 0.9,
            needs_human=risk == "high" or bool(mismatch),
            evidence=evidence,
        ))

    # The comparison: is the bid the leveler ranks first one of the late ones?
    contenders = [(b, r) for b, r in rated if (b.spec_verdict or "").lower() != "fails"]
    leader = inp.recommended_vendor_id
    if not leader:
        priced = [(b.leveled_price, b.vendor_id) for b, _ in contenders if b.leveled_price is not None]
        leader = min(priced)[1] if priced else None
    lead = next(((b, r) for b, r in rated if b.vendor_id == leader), None)
    if lead is None or lead[1].risk == "unknown":
        return [r for _, r in rated], leader, []
    lead_bid, lead_risk = lead
    on_time = [(b, r) for b, r in contenders if r.risk == "low" and b.vendor_id != leader]
    unknown = [b.vendor_id for b, r in contenders if r.risk == "unknown"]
    unrated = f" {_names(unknown)} gave no usable lead time." if unknown else ""
    chosen = "recommended" if inp.recommended_vendor_id else "the cheapest bid that doesn't fail spec"
    first_late = (lead_risk.arrival_earliest - need_by).days
    timing = (f"arrives {first_late} to {lead_risk.days_late} days after the {need_by} need-by date" if first_late > 0
              else f"could arrive up to {lead_risk.days_late} days after the {need_by} need-by date" if lead_risk.days_late > 0
              else f"arrives only {-lead_risk.days_late} days before the {need_by} need-by date")
    if lead_risk.risk == "low":
        status, text = "complies", f"{leader} ({chosen}) arrives in time if ordered by {order_date}."
    elif on_time:
        def cost(b: Bid) -> str:
            if b.leveled_price is None or not lead_bid.leveled_price:
                return b.vendor_id
            return f"{b.vendor_id} ({(b.leveled_price - lead_bid.leveled_price) / lead_bid.leveled_price:+.1%} leveled price)"
        status = "deviates"
        text = (f"{leader} ({chosen}) {timing} if ordered by {order_date}; {_names([cost(b) for b, _ in on_time])} "
                f"would arrive in time. A person should weigh the schedule against the price.")
    else:
        status = "deviates"
        late = [b.vendor_id for b, r in contenders if r.risk in ("high", "medium")]
        todo = ("Expedite, order sooner or change the schedule." if lead_risk.risk == "high" else
                "Confirm delivery dates with the vendors and prepare a fallback.")
        text = (f"{leader} ({chosen}) {timing} if ordered by {order_date}, and no bid that doesn't fail spec arrives "
                f"safely in time ({_names(late)} are late or within {inp.buffer_days} days). {todo}" if len(late) > 1 else
                f"{leader} ({chosen}) {timing} if ordered by {order_date}. {todo}")
    findings.append(Finding(
        finding_id=f"F-{len(findings) + 1}",
        topic="delivery_choice",
        status=status,
        expected=f"on site by {need_by}",
        found=f"{leader} arrives {lead_risk.arrival_earliest} to {lead_risk.arrival_latest}",
        explanation=text + (unrated if status == "deviates" else "") + (" Lead times count from drawing approval, so every arrival is later by however long "
                            "approval takes." if any(r.counts_from_approval for _, r in contenders) else ""),
        confidence=0.9,
        needs_human=status == "deviates",
        evidence=[e.model_copy() for e in evidence_of[leader]],
    ))
    return [r for _, r in rated], leader, [b.vendor_id for b, _ in on_time] if status == "deviates" else []


if __name__ == "__main__":
    output = run(Input.model_validate_json(Path(sys.argv[1]).read_text()))
    print(output.model_dump_json(indent=2))
