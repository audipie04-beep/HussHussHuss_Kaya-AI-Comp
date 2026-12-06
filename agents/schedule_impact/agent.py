"""Schedule Impact Simulator (Expert 6).

The delivery risk agent says whether an item arrives before its need-by date. This agent says what
a late delivery actually does to the project: which milestones move, by how much, how likely each
milestone is to be met, and which deliveries drive the risk. A 10-day slip on an item with 20 days
of slack costs nothing; the same slip on the critical path moves energization by 10 days.

Inputs
- The project's activity network, a CSV (columns below), cited row by row.
- Arrival ranges from the delivery risk agent's output (its placed orders in `result.items`, and the
  bids for the item being bought in `result.bids`), or given directly as `deliveries`.

What it computes
1. Critical path math (exact): early dates with most-likely durations, the critical path to each
   milestone, and for each delivered item the latest arrival date that still meets each milestone's
   target (a backward pass from the target), compared with the item's quoted arrival range.
2. A Monte Carlo forecast (seeded, so the same input always gives the same answer): durations drawn
   from their three-point ranges, arrivals drawn from the quoted ranges. For each milestone: the chance
   of meeting its target, the P10/P50/P80/P90 dates, and each delivery's criticality (the share of runs in
   which it was on the chain of work that set the milestone date).
3. Award scenarios: when the delivery output has bids for an item, the forecast is run once per bid
   (with the same random numbers, so the comparison is fair), so Amber can see what choosing each
   vendor does to the milestones.

Honesty rules
- Quoted arrival ranges are sampled uniformly: the bid says "26 to 28 weeks", nothing says which end
  is likelier. Best and worst quoted cases are reported exactly next to the percentiles.
- A lead time that counts from drawing approval is moved by however long the approval activity takes
  in the network (the delivery agent assumes approval on the order date).
- An item with no known arrival is never guessed silently: the forecast assumes it arrives on its
  need-by date (or puts no limit on it if there is none), says so, and hands the milestones it feeds
  to a person.
- Every number traces to an activity row, a delivery quote, or the stated assumptions.

Activities CSV columns (header names are matched case-insensitively):
  activity_id, name, duration_days (most likely; 0 for a milestone),
  duration_min, duration_max (optional three-point range),
  predecessors ("A110;A120SS+2;A130FF-1": FS by default, SS or FF, with a lag in days),
  needs_item (item ids that must be on site before the activity starts, ";"-separated),
  milestone_target (YYYY-MM-DD for a milestone with a target date),
  approves_item (the item whose lead time counts from this activity's finish: drawing approval),
  actual_start, actual_finish (YYYY-MM-DD), remaining_days (an activity in progress).
Durations and lags are in working days (Monday to Friday, minus `holidays`), or calendar days with
calendar="calendar_days".

Run: python -m agents.schedule_impact.agent path/to/input.json
"""

from __future__ import annotations

import bisect
import csv
import io
import json
import math
import random
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from shared.documents import Document, load
from shared.proof import THRESHOLD, quote_found
from shared.schemas import AgentOutput, Evidence, Finding, build_output

# A milestone is "likely met" at or above this chance, and "likely missed" below MISS_BELOW.
MET_AT = 0.9
MISS_BELOW = 0.5
_PRED = re.compile(r"^\s*([A-Za-z0-9_.\-]+?)\s*(?:(FS|SS|FF)\s*([+-]\s*\d+)?)?\s*$", re.IGNORECASE)
_ORDERED = re.compile(r"if ordered (\d{4}-\d{2}-\d{2})")


# ---------- input and output ----------

class Delivery(BaseModel):
    item_id: str
    arrival_earliest: date | None = None  # None: no known arrival (no order, or no lead time)
    arrival_latest: date | None = None
    source: str = ""  # "PO-1002 (V-B)", "bid V-C"
    vendor_id: str | None = None
    counts_from_approval: bool = False  # lead time starts at drawing approval, not at the order
    order_date: date | None = None  # the date the arrival range was computed from
    need_by: date | None = None  # from the project schedule, for the cross-check
    spec_verdict: str | None = None  # the spec compliance verdict for a bid: passes, fails, needs_review
    evidence: list[Evidence] = Field(default_factory=list)  # quotes the delivery agent verified


class Input(BaseModel):
    project_id: str = "alpha"
    activities_path: str
    data_date: date | None = None  # work before this date is history; defaults to today
    calendar: Literal["workdays", "calendar_days"] = "workdays"
    holidays: list[date] = Field(default_factory=list)
    # The delivery risk agent's outputs (AgentOutput dicts or saved JSON paths) and/or direct deliveries.
    delivery_outputs: list[dict[str, Any]] = Field(default_factory=list)
    delivery_output_paths: list[str] = Field(default_factory=list)
    deliveries: list[Delivery] = Field(default_factory=list)
    vendor_id: str | None = None  # which bid the main forecast uses; default: the delivery agent's leader
    spec_verdicts: dict[str, str] = Field(default_factory=dict)  # vendor_id -> spec verdict, if not in the outputs
    simulations: int = Field(5000, ge=200, le=100_000)
    seed: int = 7


class Driver(BaseModel):
    item_id: str
    criticality: float  # share of runs in which this delivery set the milestone date (ties count)


class MilestoneForecast(BaseModel):
    activity_id: str
    name: str
    target: date | None
    planned_finish: date  # most-likely durations, arrivals at the middle of their ranges
    best_case: date  # shortest durations, earliest arrivals
    worst_case: date  # longest durations, latest quoted arrivals
    p_on_time: float | None  # None when there is no target
    p10: date
    p50: date
    p80: date
    p90: date
    days_late_p50: int | None  # calendar days after target; negative = early
    days_late_p90: int | None
    drivers: list[Driver] = Field(default_factory=list)  # deliveries, most critical first
    critical_path: list[str] = Field(default_factory=list)  # planned case, first activity first
    relies_on_assumed_arrivals: list[str] = Field(default_factory=list)  # items with no known arrival


class ItemImpact(BaseModel):
    item_id: str
    source: str
    arrival_earliest: date | None  # as quoted (from the order or bid date)
    arrival_latest: date | None
    planned_arrival_latest: date | None  # after approval time in the network, if it counts from approval
    need_by_in_schedule: date | None
    needed_by: list[str] = Field(default_factory=list)  # activities that need it on site
    latest_safe_arrival: dict[str, date] = Field(default_factory=dict)  # milestone -> latest arrival meeting target
    room_days: dict[str, int] = Field(default_factory=dict)  # milestone -> latest safe minus planned latest arrival
    assumed: bool = False  # no known arrival: the forecast uses an assumption


class BidScenario(BaseModel):
    item_id: str
    vendor_id: str
    spec_verdict: str | None = None  # a bid that fails the spec is shown for comparison, never as the main case
    arrival_earliest: date
    arrival_latest: date
    p_on_time: dict[str, float | None] = Field(default_factory=dict)  # milestone -> chance
    p50: dict[str, date] = Field(default_factory=dict)
    p90: dict[str, date] = Field(default_factory=dict)


class Result(BaseModel):
    data_date: date
    calendar: str
    simulations: int
    seed: int
    scenario: str  # which bid (if any) the milestone forecast uses
    milestones: list[MilestoneForecast] = Field(default_factory=list)
    items: list[ItemImpact] = Field(default_factory=list)
    bid_scenarios: list[BidScenario] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    summary: str = ""


# ---------- calendar ----------

class Calendar:
    """Working-day indexes counted from the data date (index 0 = first working day on or after it)."""

    def __init__(self, start: date, workdays: bool, holidays: set[date], span_days: int = 4000):
        self.workdays = workdays
        days = (start + timedelta(days=n) for n in range(-span_days // 4, span_days))
        self.days = [d for d in days if not workdays or (d.weekday() < 5 and d not in holidays)]
        self.zero = bisect.bisect_left(self.days, start)

    def index(self, d: date) -> int:
        """Index of the first working day on or after d."""
        i = bisect.bisect_left(self.days, d)
        if i >= len(self.days):
            raise ValueError(f"{d} is more than 10 years from the data date")
        return i - self.zero

    def index_floor(self, d: date) -> int:
        """Index of the last working day on or before d."""
        return bisect.bisect_right(self.days, d) - 1 - self.zero

    def date(self, i: int) -> date:
        j = i + self.zero
        if not 0 <= j < len(self.days):
            raise ValueError("the schedule runs more than 10 years past the data date")
        return self.days[j]


# ---------- activities ----------

class Activity(BaseModel):
    id: str
    name: str
    row: int  # line in the CSV (1 = header), for citing
    quote: str
    ml: int
    low: int
    high: int
    preds: list[tuple[str, str, int]] = Field(default_factory=list)  # (activity, FS/SS/FF, lag)
    needs: list[str] = Field(default_factory=list)
    target: date | None = None
    approves: str | None = None
    actual_start: date | None = None
    actual_finish: date | None = None
    remaining: int | None = None


def _int(value: str, what: str) -> int | None:
    value = (value or "").strip()
    if not value:
        return None
    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"{what}: '{value}' is not a number") from None
    if number < 0 or number != int(number):
        raise ValueError(f"{what}: '{value}' must be a whole number of days, 0 or more")
    return int(number)


def _date(value: str, what: str) -> date | None:
    value = (value or "").strip()
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{what}: '{value}' is not a YYYY-MM-DD date") from None


def _read_activities(doc: Document) -> dict[str, Activity]:
    text = "\n".join(doc.pages).lstrip("﻿")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        raise ValueError("the activities file is empty")
    header = [h.strip().lower() for h in rows[0]]
    for needed in ("activity_id", "duration_days"):
        if needed not in header:
            raise ValueError(f"the activities file has no '{needed}' column (columns: {', '.join(header)})")
    activities: dict[str, Activity] = {}
    for n, cells in enumerate(rows[1:], start=2):
        if not any(c.strip() for c in cells):
            continue
        get = {h: (cells[i].strip() if i < len(cells) else "") for i, h in enumerate(header)}
        aid = get["activity_id"]
        where = f"activities row {n} ({aid or 'no id'})"
        if not aid:
            raise ValueError(f"{where}: activity_id is blank")
        if aid in activities:
            raise ValueError(f"{where}: activity_id {aid} appears twice")
        ml = _int(get["duration_days"], f"{where} duration_days")
        if ml is None:
            raise ValueError(f"{where}: duration_days is blank")
        low = _int(get.get("duration_min", ""), f"{where} duration_min")
        high = _int(get.get("duration_max", ""), f"{where} duration_max")
        low, high = (ml if low is None else low), (ml if high is None else high)
        if not low <= ml <= high:
            raise ValueError(f"{where}: needs duration_min <= duration_days <= duration_max ({low}, {ml}, {high})")
        if ml == 0 and high:
            raise ValueError(f"{where}: a milestone (duration 0) can't have a duration range")
        preds = []
        for part in filter(None, (p.strip() for p in get.get("predecessors", "").split(";"))):
            m = _PRED.match(part)
            if not m:
                raise ValueError(f"{where}: predecessor '{part}' is not like A110, A110SS+2 or A110FF-1")
            preds.append((m[1], (m[2] or "FS").upper(), int((m[3] or "0").replace(" ", ""))))
        activities[aid] = Activity(
            id=aid, name=get.get("name") or aid, row=n, quote=doc.pages[n - 1] if n - 1 < len(doc.pages) else "",
            ml=ml, low=low, high=high, preds=preds,
            needs=[i.strip() for i in get.get("needs_item", "").split(";") if i.strip()],
            target=_date(get.get("milestone_target", ""), f"{where} milestone_target"),
            approves=get.get("approves_item") or None,
            actual_start=_date(get.get("actual_start", ""), f"{where} actual_start"),
            actual_finish=_date(get.get("actual_finish", ""), f"{where} actual_finish"),
            remaining=_int(get.get("remaining_days", ""), f"{where} remaining_days"))
    for a in activities.values():
        for p, _, _ in a.preds:
            if p not in activities:
                raise ValueError(f"activity {a.id} (row {a.row}) has predecessor {p}, which is not in the file")
    return activities


def _topological(activities: dict[str, Activity], approver: dict[str, str]) -> list[str]:
    """Activities in dependency order; an item's approval activity comes before the work that needs it."""
    deps = {a.id: {p for p, _, _ in a.preds} | {approver[i] for i in a.needs if i in approver} for a in activities.values()}
    order, state = [], {}

    def visit(node: str, path: list[str]) -> None:
        if state.get(node) == 2:
            return
        if state.get(node) == 1:
            cycle = path[path.index(node):] + [node]
            raise ValueError("the schedule logic loops: " + " -> ".join(cycle))
        state[node] = 1
        for d in sorted(deps[node]):
            visit(d, path + [node])
        state[node] = 2
        order.append(node)

    for node in activities:
        visit(node, [])
    return order


# ---------- deliveries ----------

def _deliveries_from_output(payload: dict[str, Any]) -> list[Delivery]:
    """Arrival ranges from a delivery risk output: placed orders and bids, with their verified quotes."""
    result = payload.get("result") or {}
    findings = payload.get("findings") or []
    by_topic = {str(f.get("topic", "")): f for f in findings}

    def quotes(finding: dict | None) -> list[Evidence]:
        return [Evidence.model_validate(e) for e in (finding or {}).get("evidence") or [] if e.get("verified")]

    out = []
    for it in result.get("items") or []:
        if it.get("received_date"):
            earliest = latest = date.fromisoformat(str(it["received_date"]))
        else:
            earliest = it.get("arrival_earliest") and date.fromisoformat(str(it["arrival_earliest"]))
            latest = it.get("arrival_latest") and date.fromisoformat(str(it["arrival_latest"]))
        f = by_topic.get(f"{it.get('po_id')}/delivery") or next(
            (x for x in findings if str(x.get("topic", "")).startswith(str(it.get("po_id")))), None)
        out.append(Delivery(item_id=str(it["item_id"]), arrival_earliest=earliest or None, arrival_latest=latest or None,
                            source=f"{it.get('po_id')} ({it.get('vendor_id')})", vendor_id=it.get("vendor_id"),
                            need_by=it.get("need_by"), evidence=quotes(f)))
    item_id = payload.get("item_id")
    for b in result.get("bids") or []:
        f = by_topic.get(f"{b.get('vendor_id')}/delivery")
        ordered = _ORDERED.search(str((f or {}).get("found") or ""))
        out.append(Delivery(item_id=str(item_id), arrival_earliest=b.get("arrival_earliest"),
                            arrival_latest=b.get("arrival_latest"), source=f"bid {b.get('vendor_id')}",
                            vendor_id=b.get("vendor_id"), counts_from_approval=bool(b.get("counts_from_approval")),
                            order_date=date.fromisoformat(ordered[1]) if ordered else None,
                            need_by=b.get("need_by"), spec_verdict=b.get("spec_verdict"), evidence=quotes(f)))
    return out


# ---------- the network math ----------

class Network:
    """Critical path math on working-day indexes. Conventions (as in Primavera P6 and MS Project):
    an activity of d days starting on day s works days s..s+d-1 (its finish day); a finish successor
    starts the next working day; a milestone (0 days) happens on the finish day of the work before it;
    a start milestone (no predecessors) lets its successors start the same day; an item that arrives on
    day D can be installed from day D."""

    def __init__(self, activities: dict[str, Activity], cal: Calendar, data_date: date):
        self.acts = activities
        self.cal = cal
        self.data_date = data_date
        self.approver = {a.approves: a.id for a in activities.values() if a.approves}
        self.order = _topological(activities, self.approver)

    def _start_milestone(self, aid: str) -> bool:
        a = self.acts[aid]
        return a.ml == 0 and not a.preds

    def forward(self, dur: dict[str, int], arrival: dict[str, tuple[date | None, Delivery | None]],
                trace: bool = False) -> tuple[dict[str, int], dict[str, int], dict[str, list]]:
        """Early start and finish day of each activity (finish = last working day; a milestone's own day).
        With trace, also what set each start: ("act", id), ("item", item) or ("start", None)."""
        es: dict[str, int] = {}
        fd: dict[str, int] = {}
        why: dict[str, list] = {}
        cal = self.cal
        for aid in self.order:
            a = self.acts[aid]
            d = dur[aid]
            if a.actual_finish or a.remaining is not None:
                # Done (fixed in the past), or in progress (finishes `remaining` working days from the data date).
                fd[aid] = cal.index_floor(a.actual_finish) if a.actual_finish else a.remaining - 1
                es[aid] = cal.index(a.actual_start) if a.actual_start else (fd[aid] - d + 1 if d else fd[aid])
                why[aid] = [("start", None)]
                continue
            limits: list[tuple[int, tuple]] = [(0, ("start", None))]
            for p, kind, lag in a.preds:
                if kind == "FS":
                    anchor = es[p] - 1 if self._start_milestone(p) else fd[p]
                    bound = anchor + lag + (1 if d else 0)
                elif kind == "SS":
                    bound = es[p] + lag
                else:  # FF: finish no earlier than the predecessor's finish plus lag
                    bound = fd[p] + lag - (d - 1 if d else 0)
                limits.append((bound, ("act", p)))
            for item in a.needs:
                when, delivery = arrival.get(item, (None, None))
                if when is None:
                    continue
                if delivery is not None and delivery.counts_from_approval and item in self.approver:
                    approved = cal.date(fd[self.approver[item]])
                    shift = (approved - (delivery.order_date or self.data_date)).days
                    when = when + timedelta(days=max(0, shift))
                limits.append((cal.index(when), ("item", item)))
            start = max(b for b, _ in limits)
            es[aid], fd[aid] = start, (start + d - 1 if d else start)
            if trace:
                why[aid] = [src for b, src in limits if b == start]
        return es, fd, why

    def event_date(self, aid: str, es: dict[str, int], fd: dict[str, int]) -> date:
        """The finish date of an activity, or the date a milestone happens."""
        return self.cal.date(fd[aid])

    def ancestors(self, aid: str) -> set[str]:
        seen, stack = set(), [aid]
        while stack:
            node = stack.pop()
            for p, _, _ in self.acts[node].preds:
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
            for item in self.acts[node].needs:
                if item in self.approver and self.approver[item] not in seen:
                    seen.add(self.approver[item])
                    stack.append(self.approver[item])
        return seen

    def late_starts(self, milestone: str, dur: dict[str, int]) -> dict[str, int]:
        """Latest start day of each activity that still lets `milestone` happen by its target
        (a backward pass from the target, with the same conventions as forward())."""
        members = self.ancestors(milestone) | {milestone}
        lfd: dict[str, float] = {aid: math.inf for aid in members}
        lfd[milestone] = self.cal.index_floor(self.acts[milestone].target)
        ls: dict[str, float] = {}
        for aid in reversed(self.order):
            if aid not in members:
                continue
            d = dur[aid]
            ls[aid] = lfd[aid] - d + 1 if d else lfd[aid]
            for p, kind, lag in self.acts[aid].preds:
                if p not in members:
                    continue
                dp = dur[p]
                if kind == "FS":
                    bound = ls[aid] - lag - (1 if d else 0) + (1 if self._start_milestone(p) else 0)
                elif kind == "SS":
                    bound = ls[aid] - lag + (dp - 1 if dp else 0)
                else:
                    bound = lfd[aid] - lag
                lfd[p] = min(lfd[p], bound)
        return {aid: int(v) for aid, v in ls.items() if v != math.inf}

    def driving_chain(self, milestone: str, why: dict[str, list]) -> tuple[list[str], set[str]]:
        """One driving chain of activities and every delivery on any driving chain (ties count)."""
        items, seen = set(), set()
        stack = [milestone]
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            for kind, ref in why.get(node, []):
                if kind == "item":
                    items.add(ref)
                elif kind == "act":
                    stack.append(ref)
        chain, node = [], milestone
        while node:
            chain.append(node)
            node = next((ref for kind, ref in why.get(node, []) if kind == "act"), None)
        return list(reversed(chain)), items


# ---------- the agent ----------

def _row_evidence(doc: Document, a: Activity) -> Evidence:
    return Evidence(doc_id=doc.doc_id, file=doc.path.name, page=a.row, quote=a.quote)


def _pct(sorted_values: list[int], p: float) -> int:
    return sorted_values[max(0, math.ceil(p * len(sorted_values)) - 1)]


def run(inp: Input) -> AgentOutput[Result]:
    started = time.perf_counter()
    data_date = inp.data_date or date.today()
    doc = load(inp.activities_path, doc_id="ACTIVITIES")
    acts = _read_activities(doc)
    cal = Calendar(data_date, inp.calendar == "workdays", set(inp.holidays))
    net = Network(acts, cal, data_date)
    milestones = [a for a in acts.values() if a.ml == 0 and (a.target or not any(
        a.id in {p for p, _, _ in b.preds} for b in acts.values()))]
    if not milestones:
        raise ValueError("the activities file has no milestone (an activity with duration 0)")

    # Deliveries: direct ones, then the delivery agent's. Bids for an item replace its placed orders.
    payloads = list(inp.delivery_outputs) + [json.loads(Path(p).read_text(encoding="utf-8"))
                                             for p in inp.delivery_output_paths]
    deliveries = list(inp.deliveries) + [d for p in payloads for d in _deliveries_from_output(p)]
    leader = inp.vendor_id or next((p.get("result", {}).get("leader_vendor_id") for p in payloads
                                    if p.get("result", {}).get("leader_vendor_id")), None)
    bids: dict[str, list[Delivery]] = {}
    orders: dict[str, list[Delivery]] = {}
    for d in deliveries:
        if d.vendor_id in inp.spec_verdicts:
            d.spec_verdict = inp.spec_verdicts[d.vendor_id]
        (bids if d.source.startswith("bid ") else orders).setdefault(d.item_id, []).append(d)
    assumptions: list[str] = [
        f"Durations in {'working days (Monday to Friday' + (', minus holidays' if inp.holidays else '') + ')' if inp.calendar == 'workdays' else 'calendar days'}; "
        f"{inp.simulations} simulated runs, seed {inp.seed}: the same input always gives the same answer.",
        "Each quoted arrival is equally likely anywhere in its range; durations follow a triangle over their "
        "min, most likely and max.",
    ]
    for item in sorted(set(bids) & set(orders)):
        assumptions.append(f"{item} has bids and a placed order; the forecast uses the bids (the item being bought).")
    needed = sorted({i for a in acts.values() for i in a.needs})
    for item in sorted((set(bids) | set(orders)) - set(needed)):
        assumptions.append(f"{item} has a delivery but no activity needs it (no needs_item), so it doesn't affect the forecast.")
    unknown = sorted(i for i in needed if not any(d.arrival_latest for d in bids.get(i, []) + orders.get(i, [])))
    need_by = {d.item_id: d.need_by for d in deliveries if d.need_by}
    assumed_arrival: dict[str, date | None] = {}
    for item in unknown:
        assumed_arrival[item] = need_by.get(item)
        assumptions.append(
            f"{item}: no known arrival (no order, or no lead time) - assumed on site on its need-by date "
            f"{need_by[item]}." if need_by.get(item) else
            f"{item}: no known arrival and no need-by date - assumed on site whenever it is needed (optimistic).")
    if leader and bids and not any(d.vendor_id == leader for v in bids.values() for d in v):
        assumptions.append(f"The chosen vendor {leader} has no bid in the delivery outputs; using the earliest bid.")
        leader = None

    def scenario_arrivals(choice: dict[str, Delivery]) -> dict[str, list[Delivery]]:
        out = {i: [d for d in v if d.arrival_latest] for i, v in orders.items() if i not in bids}
        out = {i: v for i, v in out.items() if v}  # an order with no lead time is an assumed arrival
        out.update({i: [d] for i, d in choice.items()})
        return out

    def pick(vendor: str | None) -> dict[str, Delivery]:
        """The bid each item's main forecast uses: the chosen vendor's, else the earliest that doesn't fail spec."""
        chosen = {}
        for item, v in bids.items():
            usable = [d for d in v if d.arrival_latest and (d.spec_verdict or "").lower() != "fails"] or [
                d for d in v if d.arrival_latest]
            if not usable:
                continue
            chosen[item] = next((d for d in usable if d.vendor_id == vendor), None) or min(
                usable, key=lambda d: (d.arrival_latest, d.vendor_id or ""))
        return chosen

    def arrivals_at(per_item: dict[str, list[Delivery]], where: str, rng: random.Random | None = None):
        """One arrival per item: the latest of its deliveries (all parts must be on site)."""
        out: dict[str, tuple[date | None, Delivery | None]] = {}
        for item, ds in per_item.items():
            picks = []
            for d in ds:
                lo, hi = d.arrival_earliest or d.arrival_latest, d.arrival_latest
                span = (hi - lo).days
                off = {"early": 0, "late": span, "mid": span // 2}.get(where)
                if off is None:
                    off = rng.randint(0, span)
                picks.append((lo + timedelta(days=off), d))
            out[item] = max(picks, key=lambda x: x[0])
        for item, when in assumed_arrival.items():
            out[item] = (when, None)
        return out

    def durations(where: str, rng: random.Random | None = None) -> dict[str, int]:
        if where in ("early", "late", "mid"):
            return {a.id: {"early": a.low, "late": a.high, "mid": a.ml}[where] for a in acts.values()}
        return {a.id: a.ml if a.low == a.high else round(rng.triangular(a.low, a.high, a.ml)) for a in acts.values()}

    def simulate(per_item: dict[str, list[Delivery]]):
        rng_d, rng_a = random.Random(inp.seed), random.Random(inp.seed + 1)
        finishes = {m.id: [] for m in milestones}
        critical = {m.id: {} for m in milestones}
        for _ in range(inp.simulations):
            es, ef, why = net.forward(durations("sample", rng_d), arrivals_at(per_item, "sample", rng_a), trace=True)
            for m in milestones:
                finishes[m.id].append(es[m.id])
                _, items = net.driving_chain(m.id, why)
                for item in items:
                    critical[m.id][item] = critical[m.id].get(item, 0) + 1
        return finishes, critical

    def p_on_time(m: Activity, values: list[int]) -> float | None:
        if not m.target:
            return None
        return round(sum(v <= cal.index_floor(m.target) for v in values) / len(values), 3)

    # Award scenarios: one forecast per bid, same random numbers.
    scenarios: list[BidScenario] = []
    for item, v in sorted(bids.items()):
        for d in v:
            if not d.arrival_latest:
                continue
            choice = pick(leader)
            choice[item] = d
            fin, _ = simulate(scenario_arrivals(choice))
            sc = BidScenario(item_id=item, vendor_id=d.vendor_id or "?", spec_verdict=d.spec_verdict,
                             arrival_earliest=d.arrival_earliest or d.arrival_latest, arrival_latest=d.arrival_latest)
            for m in milestones:
                vals = sorted(fin[m.id])
                sc.p_on_time[m.id] = p_on_time(m, vals)
                sc.p50[m.id], sc.p90[m.id] = cal.date(_pct(vals, 0.5)), cal.date(_pct(vals, 0.9))
            scenarios.append(sc)

    main_choice = pick(leader)
    per_item = scenario_arrivals(main_choice)
    scenario_name = (", ".join(f"{i}: bid {d.vendor_id}" + (" (the leader)" if d.vendor_id == leader else " (earliest)")
                               for i, d in sorted(main_choice.items())) or "placed orders only")
    finishes, critical = simulate(per_item)
    planned = net.forward(durations("mid"), arrivals_at(per_item, "mid"), trace=True)
    best = net.forward(durations("early"), arrivals_at(per_item, "early"))
    worst = net.forward(durations("late"), arrivals_at(per_item, "late"))
    ml = durations("mid")

    forecasts: list[MilestoneForecast] = []
    for m in milestones:
        vals = sorted(finishes[m.id])
        chain, _ = net.driving_chain(m.id, planned[2])
        anc = net.ancestors(m.id)
        relies = sorted(i for i in assumed_arrival if any(i in acts[a].needs for a in anc | {m.id}))
        p = p_on_time(m, vals)
        late = (lambda idx: (cal.date(idx) - m.target).days if m.target else None)
        forecasts.append(MilestoneForecast(
            activity_id=m.id, name=m.name, target=m.target,
            planned_finish=net.event_date(m.id, planned[0], planned[1]),
            best_case=net.event_date(m.id, best[0], best[1]), worst_case=net.event_date(m.id, worst[0], worst[1]),
            p_on_time=p, p10=cal.date(_pct(vals, 0.1)), p50=cal.date(_pct(vals, 0.5)),
            p80=cal.date(_pct(vals, 0.8)), p90=cal.date(_pct(vals, 0.9)),
            days_late_p50=late(_pct(vals, 0.5)), days_late_p90=late(_pct(vals, 0.9)),
            drivers=sorted((Driver(item_id=i, criticality=round(c / inp.simulations, 3))
                            for i, c in critical[m.id].items()), key=lambda d: -d.criticality),
            critical_path=chain, relies_on_assumed_arrivals=relies))

    # Items: latest safe arrival for each milestone with a target, against the planned arrival.
    late_starts = {m.id: net.late_starts(m.id, ml) for m in milestones if m.target}
    impacts: list[ItemImpact] = []
    for item in needed:
        users = [a.id for a in acts.values() if item in a.needs]
        ds = per_item.get(item, [])
        quoted_lo = min((d.arrival_earliest or d.arrival_latest for d in ds), default=None)
        quoted_hi = max((d.arrival_latest for d in ds), default=None)
        planned_hi = None
        if ds:
            when, d = arrivals_at({item: ds}, "late")[item]
            if d is not None and d.counts_from_approval and item in net.approver:
                approved = net.event_date(net.approver[item], planned[0], planned[1])
                when = when + timedelta(days=max(0, (approved - (d.order_date or data_date)).days))
            planned_hi = when
        imp = ItemImpact(item_id=item, source=", ".join(d.source for d in ds) or "none",
                         arrival_earliest=quoted_lo, arrival_latest=quoted_hi, planned_arrival_latest=planned_hi,
                         need_by_in_schedule=need_by.get(item), needed_by=users, assumed=item in assumed_arrival)
        for mid, ls in late_starts.items():
            relevant = [ls[a] for a in users if a in ls]
            if not relevant:
                continue
            safe = cal.date(min(relevant))
            imp.latest_safe_arrival[mid] = safe
            if planned_hi:
                imp.room_days[mid] = (safe - planned_hi).days
        impacts.append(imp)

    # ---------- findings ----------
    findings: list[Finding] = []
    delivery_ev = {d.item_id: d.evidence for v in per_item.values() for d in v}

    def add(**kw) -> None:
        findings.append(Finding(finding_id=f"F-{len(findings) + 1:03d}", **kw))

    for f in forecasts:
        m = acts[f.activity_id]
        if f.target is None:
            continue
        p = f.p_on_time or 0.0
        status = "complies" if p >= MET_AT else "deviates" if p < MISS_BELOW else "unclear"
        top = [d for d in f.drivers if d.criticality >= 0.05][:3]
        drivers = (", ".join(f"{d.item_id} ({d.criticality:.0%} of runs)" for d in top)
                   if top else "no delivery: the work itself sets the date")
        caveat = (f" This relies on assumed arrivals for {', '.join(f.relies_on_assumed_arrivals)}."
                  if f.relies_on_assumed_arrivals else "")
        add(topic=f"milestone/{m.id}", status=status, expected=f"{m.name} by {f.target}",
            found=f"{p:.0%} chance on time; likely {f.p50} (90% by {f.p90})",
            explanation=(f"{m.name}: {p:.0%} chance of meeting {f.target}. Likely date {f.p50} "
                         f"({f.days_late_p50:+d} days), 90% by {f.p90}; quoted best case {f.best_case}, worst "
                         f"case {f.worst_case}. Deliveries that set the date: {drivers}.{caveat}"),
            confidence=0.6 if f.relies_on_assumed_arrivals else 0.9,
            needs_human=status != "complies" or bool(f.relies_on_assumed_arrivals),
            evidence=[_row_evidence(doc, m)] + [e for d in top for e in delivery_ev.get(d.item_id, [])[:1]])

    for imp in impacts:
        rows = [_row_evidence(doc, acts[a]) for a in imp.needed_by[:1]]
        if imp.assumed:
            add(topic=f"{imp.item_id}/arrival", status="missing", expected="a known arrival date range",
                found=None, explanation=(f"No order or lead time for {imp.item_id}, so its effect on the schedule "
                                         "is assumed, not known. Ask the vendor for a delivery date."),
                confidence=0.5, needs_human=True, evidence=rows)
            continue
        if not imp.room_days:
            continue
        tightest = min(imp.room_days, key=imp.room_days.get)
        room = imp.room_days[tightest]
        safe = imp.latest_safe_arrival[tightest]
        approval = (" (after the drawing approval time in the schedule)"
                    if imp.planned_arrival_latest != imp.arrival_latest else "")
        need = imp.need_by_in_schedule
        need_note = ""
        if need and need > safe:
            need_note = (f" The schedule's need-by date {need} is {(need - safe).days} days later than the "
                         f"network allows: a delivery rated on time against {need} can still make "
                         f"{acts[tightest].name} late.")
        elif need and need < safe:
            need_note = f" The need-by date {need} leaves {(safe - need).days} days of margin before that."
        add(topic=f"{imp.item_id}/schedule_room",
            status="complies" if room >= 0 else "deviates",
            expected=f"on site by {safe} to meet {acts[tightest].name} ({acts[tightest].target})",
            found=f"latest planned arrival {imp.planned_arrival_latest}{approval}",
            explanation=((f"{imp.item_id} can arrive up to {room} days after its latest planned arrival without "
                          f"moving {acts[tightest].name}." if room >= 0 else
                          f"Arriving at its latest planned date, {imp.item_id} pushes {acts[tightest].name} at "
                          f"least {-room} days past {acts[tightest].target}: each day later moves it another day.")
                         + need_note),
            confidence=0.9 if not (need and need > safe) else 0.7,
            needs_human=room < 0 or bool(need and need > safe),
            evidence=rows + delivery_ev.get(imp.item_id, [])[:2])

    # Activity rows are checked against the CSV here. Delivery quotes were checked by the delivery
    # agent (only its verified ones are carried over); quotes given directly keep the flag they came with.
    for f in findings:
        for ev in f.evidence:
            if ev.doc_id == doc.doc_id:
                ev.verified = bool(ev.page and ev.page <= len(doc.pages) and quote_found(ev.quote, doc.pages[ev.page - 1]))
        if not f.evidence or not all(ev.verified for ev in f.evidence):
            f.confidence = min(f.confidence, 0.3)
            f.needs_human = True
        if f.confidence < THRESHOLD:
            f.needs_human = True

    # ---------- summary ----------
    parts = []
    for f in forecasts:
        if f.target is None:
            continue
        top = f.drivers[0] if f.drivers and f.drivers[0].criticality >= 0.05 else None
        parts.append(f"{f.name} (target {f.target}): {f.p_on_time:.0%} chance on time, likely {f.p50}"
                     + (f", driven by {top.item_id} in {top.criticality:.0%} of runs" if top else ""))
    if scenarios:
        for item in sorted({s.item_id for s in scenarios}):
            ss = [s for s in scenarios if s.item_id == item]
            last = next((m.id for m in reversed(milestones) if m.target), milestones[-1].id)
            ranked = sorted(ss, key=lambda s: s.p50[last])
            parts.append(f"{item} award options for {acts[last].name}: " + "; ".join(
                f"{s.vendor_id}{' (fails spec)' if (s.spec_verdict or '').lower() == 'fails' else ''} likely {s.p50[last]}"
                + (f" ({s.p_on_time[last]:.0%} on time)" if s.p_on_time[last] is not None else "")
                for s in ranked))
    summary = ". ".join(parts) + "." if parts else "No milestones with targets to forecast."

    result = Result(data_date=data_date, calendar=inp.calendar, simulations=inp.simulations, seed=inp.seed,
                    scenario=scenario_name, milestones=forecasts, items=impacts, bid_scenarios=scenarios,
                    assumptions=assumptions, summary=summary)
    item_label = ",".join(sorted(bids)) or "project"
    return build_output("schedule_impact", inp.project_id, item_label, findings, result, started)


if __name__ == "__main__":
    output = run(Input.model_validate_json(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print(output.model_dump_json(indent=2))
