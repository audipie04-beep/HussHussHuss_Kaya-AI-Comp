"""Lead Time Predictor: a realistic lead-time range for each item, and what drives it.

Run: python -m agents.lead_time.agent path/to/input.json
No AI model is called: every number comes from a document, an order record or a published figure
that is cited, so the run is free and takes well under a second.

Where the range comes from, best evidence first:
  1. The vendor's own quoted lead time: a bid (bid leveler output, or a quote and its document) or an
     open purchase order. A quote that can't be found in its document is not used.
  2. Our own order history: orders that were received, compared with what the vendor quoted. A vendor
     that delivered past its quoted maximum before gets a later high end, by its worst overrun.
  3. Published market figures (data/lead_times/market.csv): each row is one figure from one public
     source, with its link, date and the exact sentence, checked word for word against the page when
     the table was built (scripts/check_lead_time_sources.py re-checks them). Sources are grouped so
     that pages repeating the same original data count once; the typical range is the median of the
     sources' low ends to the median of their high ends. The planning range is P10-P90 of the sources'
     ranges, widened for sources not in the table by a spread chosen on market.csv alone
     (agents/lead_time/calibrate.py), and never narrower than the typical range.

It always gives a range, never one number, and says why: equipment type and size, the vendor's quote,
its record, whether the clock starts at drawing approval, how many sources agree and how old they are.
A quote shorter than the market's typical shortest lead time is flagged: plan for the market range
until the vendor confirms a production slot in writing. A range from market figures alone is an
estimate, not a commitment, so it always goes to a person with "get a quote".

Input formats:
  orders CSV:   po_id,item_id,vendor_id,order_date,lead_time_weeks_min,lead_time_weeks_max
                (optional received_date, status, description). Received rows are history; open rows are
                quotes. Lead times may be "12", "12 weeks", "3 months" or "90 days"; "TBD" = not given.
  schedule CSV: item_id,need_by_date (optional description): items with no order get a market estimate.
  market CSV:   see data/lead_times/README.md.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from shared.documents import load
from shared.proof import THRESHOLD, quote_found
from shared.schemas import AgentOutput, Evidence, Finding, build_output

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MARKET = ROOT / "data" / "lead_times" / "market.csv"
DEFAULT_STAGES = ROOT / "data" / "lead_times" / "stages.csv"

CONFIG = {
    # Market figures older than this (months before as_of) are only used when too few newer ones exist.
    "stale_after_months": 18,
    # Sources disagree when the longest typical high end is more than this many times the shortest.
    "disagree_ratio": 2.0,
    # A published figure counts as "a similar size" within this factor of the item's rating.
    "size_factor": 4.0,
    # A vendor counts as late on a past order when it arrived more than this many days after its quoted max.
    "late_grace_days": 7,
    # How far a source we haven't seen can sit from the ones we have, for market-based P10-P90 (standard
    # deviation of a log-normal factor; see _percentiles). Chosen by `python -m agents.lead_time.calibrate`
    # on market.csv alone (leave one source out): the smallest value holding 80% of left-out figures.
    "market_spread": 0.39,
}

# Equipment families, matched on the item id and description. Only the taxonomy lives here; every
# number comes from the market table, so a new category needs only new rows there (and a line here).
_FAMILIES = [
    ("switchgear", r"\bswgr\b|switch ?gear"),
    ("switchboard", r"\bswbd\b|switchboard"),
    ("transformer", r"\bxfmrs?\b|\bxfr\b|transformer"),
    ("generator", r"\bgen\b|\bgenset\b|generator"),
    ("ups", r"\bups\b|uninterruptible"),
    ("chiller", r"\bchiller|\bchlr\b"),
    ("crah_crac", r"\bcrah\b|\bcrac\b|computer room air"),
    ("pdu", r"\bpdus?\b|\brpps?\b|power distribution unit|remote power panel"),
    ("ats", r"\bats\b|transfer switch"),
    ("busway", r"\bbusway|\bbus ?duct"),
    ("cooling_tower", r"cooling tower"),
    ("panelboard", r"\bpanel|\bpnl\b"),
]
# When a specific category has fewer than two sources, figures that don't say the class are added.
_FALLBACK = {"switchgear_lv": "switchgear_unspecified", "switchgear_mv": "switchgear_unspecified",
             "transformer_distribution": "transformer_unspecified", "transformer_power": "transformer_unspecified"}
_RATING = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*-?\s*(kva|mva|kw|mw|kv|v)\b", re.I)
_APPROVAL = re.compile(r"approv|submittal|release for (?:manufactur|production|fabrication)", re.I)
_FROM_ORDER = re.compile(r"\baro\b|after receipt of (?:order|po)|from (?:order|po|purchase order)", re.I)

Basis = Literal["vendor_quote", "vendor_quote_and_history", "vendor_quote_below_market", "market",
                "market_and_own_history", "own_history", "none"]


# ---------- input ----------

class ItemRequest(BaseModel):
    item_id: str
    description: str | None = None  # e.g. "480 V switchgear, 4000 A"; helps pick the category and size
    category: str | None = None  # a category key of the market table; worked out from id/description if not given
    vendor_id: str | None = None
    order_date: date | None = None  # turns weeks into arrival dates; defaults to Input.order_date
    quoted_weeks_min: float | None = None
    quoted_weeks_max: float | None = None
    quote: str | None = None  # the vendor's own words for the lead time
    quote_path: str | None = None  # the document the quote is from, so it can be checked
    counts_from_approval: bool | None = None  # worked out from the quote's words if not given


class Input(BaseModel):
    project_id: str = "alpha"
    items: list[ItemRequest] = []
    bid_leveler_outputs: list[dict[str, Any]] = []  # each bid's lead time is a quote for the output's item
    bid_leveler_output_paths: list[str] = []
    orders_path: str | None = None  # open orders are quotes; received ones are history
    history_paths: list[str] = []  # more order files (earlier projects) used only as history
    schedule_path: str | None = None  # items here with no order get an estimate
    market_path: str = str(DEFAULT_MARKET)
    stages_path: str = str(DEFAULT_STAGES)
    as_of: date | None = None  # defaults to today; market figures published later are ignored
    order_date: date | None = None  # planned order date for items not ordered yet; defaults to as_of


# ---------- output ----------

class StageDriver(BaseModel):
    stage: Literal["drawing_approval", "fabrication", "factory_test", "transit"]
    weeks_low: float
    weeks_high: float
    source_label: str  # e.g. "simulated" or cited public report
    note: str

class SourceUsed(BaseModel):
    row_id: str
    publisher: str
    published: str
    url: str
    quote: str
    weeks_low: float | None
    weeks_high: float | None
    subtype: str
    region: str
    line: int  # line in the market table


class History(BaseModel):
    vendor_id: str | None  # None: every vendor's orders for this category
    orders: int
    late: int  # arrived more than a week after the quoted maximum
    weeks_min: float
    weeks_max: float
    worst_overrun: float | None  # actual / quoted max on the latest order, e.g. 1.25 = 25% past the quote
    po_ids: list[str]


class Prediction(BaseModel):
    item_id: str
    vendor_id: str | None
    category: str | None
    category_basis: Literal["given", "from item id/description", "unknown"]
    basis: Basis
    weeks_low: float | None  # the planning range
    weeks_high: float | None
    p10_weeks: float | None = None  # 10th / 50th / 90th percentile of the distribution in percentile_method
    p50_weeks: float | None = None
    p90_weeks: float | None = None
    percentile_method: str | None = None  # how P10/P50/P90 were worked out, in words
    evidence_thin: bool = False
    stage_breakdown: list[StageDriver] = Field(default_factory=list)
    order_date: date | None
    arrival_earliest: date | None  # order_date + the range (from drawing approval, if counts_from_approval)
    arrival_latest: date | None
    counts_from_approval: bool | None
    quoted_weeks: tuple[float, float] | None
    quote_checked: bool | None  # None: no quote
    quote_vs_market: Literal["within", "shorter", "longer", "no_market_data", "no_quote"]
    market_typical: tuple[float | None, float | None] | None  # median low end, median high end
    market_spread: tuple[float | None, float | None] | None  # shortest low end, longest high end
    market_sources: int
    market_newest: str | None
    market_oldest: str | None
    market_categories: list[str] = []  # categories the figures came from (a fallback is named here)
    history: History | None
    drivers: list[str]
    sources: list[SourceUsed]
    confidence: float


class Result(BaseModel):
    as_of: date
    market_path: str
    predictions: list[Prediction]
    summary: str


# ---------- reading inputs ----------

@dataclass
class _MarketRow:
    row_id: str
    category: str
    subtype: str
    low: float | None
    high: float | None
    published: date
    published_text: str
    publisher: str
    group: str
    url: str
    quote: str
    region: str
    line: int
    line_text: str


def _published(text: str, line: int) -> date:
    """YYYY-MM-DD, YYYY-MM (first of the month) or YYYY (1 January)."""
    text = text.strip()
    m = re.fullmatch(r"(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?", text)
    try:
        if m:
            return date(int(m.group(1)), int(m.group(2) or 1), int(m.group(3) or 1))
    except ValueError:
        pass
    raise ValueError(f"market table line {line}: published {text!r} is not YYYY-MM-DD, YYYY-MM or YYYY")


def _num(text: str | None) -> float | None:
    text = (text or "").strip()
    return float(text) if text else None


def _load_market(path: str) -> tuple[list[_MarketRow], list[str]]:
    p = Path(path)
    if not p.exists():
        raise ValueError(f"market table {path} not found")
    lines = p.read_text(encoding="utf-8").splitlines()
    need = {"row_id", "category", "subtype", "weeks_low", "weeks_high", "published", "publisher", "cites",
            "url", "quote", "region"}
    rows, notes = [], []
    with p.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = need - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"market table {path} is missing columns: {', '.join(sorted(missing))}")
        for raw in reader:
            line = reader.line_num
            low, high = _num(raw["weeks_low"]), _num(raw["weeks_high"])
            if low is None and high is None:
                raise ValueError(f"market table line {line}: weeks_low and weeks_high are both blank")
            if low is not None and high is not None and low > high:
                raise ValueError(f"market table line {line}: weeks_low is more than weeks_high")
            if not re.match(r"https?://\S+$", raw["url"].strip()):
                raise ValueError(f"market table line {line}: url must be a public http(s) link, so every figure "
                                 "can be traced to where it was published")
            # The row's cells joined with " | ", so a CSV comma next to a number ("...p=14021,48-60 weeks")
            # isn't read as the quote being cut out of a longer number.
            text = " | ".join((v or "").strip() for v in raw.values() if isinstance(v, str))
            if not quote_found(raw["quote"], text):
                notes.append(f"market row {raw['row_id']} skipped: its quote is not on its own line")
                continue
            group = (raw["cites"] or raw["publisher"]).strip().lower()
            rows.append(_MarketRow(raw["row_id"], raw["category"].strip(), raw["subtype"].strip(), low, high,
                                   _published(raw["published"], line), raw["published"].strip(),
                                   raw["publisher"].strip(), group, raw["url"].strip(), raw["quote"].strip(),
                                   raw["region"].strip(), line, text))
    return rows, notes


def _weeks(text: str | None) -> float | None:
    """'12', '12 weeks', '3 months', '90 days' -> weeks. Blank or 'TBD' -> None."""
    text = (text or "").strip().lower()
    if not text or re.fullmatch(r"(tbd|tba|n/?a|unknown|-+)", text):
        return None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(weeks?|wks?|w|months?|mos?|days?|d)?", text)
    if not m:
        raise ValueError(f"lead time {text!r} is not a number of weeks, months or days")
    value, unit = float(m.group(1)), (m.group(2) or "w")
    return round(value / 7, 1) if unit.startswith("d") else round(value * 4.345, 1) if unit.startswith("m") else value


def _date(text: str | None, what: str) -> date | None:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise ValueError(f"{what} {text!r} is not a YYYY-MM-DD date") from None


@dataclass
class _Order:
    po_id: str
    item_id: str
    vendor_id: str
    description: str
    order_date: date | None
    low: float | None
    high: float | None
    received: date | None
    line: int
    line_text: str
    doc_id: str
    file: str


def _load_orders(path: str) -> list[_Order]:
    p = Path(path)
    lines = p.read_text(encoding="utf-8").splitlines()
    out = []
    with p.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            if not any((v or "").strip() for v in raw.values()):
                continue
            status = (raw.get("status") or "").strip().lower()
            if status.startswith(("cancel", "void")):
                continue
            line = reader.line_num
            where = f"{p.name} line {line}"
            out.append(_Order(
                po_id=(raw.get("po_id") or "").strip(), item_id=(raw.get("item_id") or "").strip(),
                vendor_id=(raw.get("vendor_id") or "").strip(), description=(raw.get("description") or "").strip(),
                order_date=_date(raw.get("order_date"), f"{where}: order_date"),
                low=_weeks(raw.get("lead_time_weeks_min")), high=_weeks(raw.get("lead_time_weeks_max")),
                received=_date(raw.get("received_date"), f"{where}: received_date"),
                line=line, line_text=lines[line - 1], doc_id=p.stem, file=p.name))
    return out


# ---------- category and size ----------

def _ratings(text: str) -> dict[str, float]:
    """'2000KVA' -> {'kva': 2000}; '2.5 MVA' -> {'kva': 2500}; '480V' -> {'v': 480}."""
    out: dict[str, float] = {}
    for value, unit in _RATING.findall(text or ""):
        v, u = float(value.replace(",", "")), unit.lower()
        if u in ("mva", "mw", "kv"):
            v, u = v * 1000, {"mva": "kva", "mw": "kw", "kv": "v"}[u]
        out.setdefault(u, v)
    return out


def _category(item_id: str, description: str | None, known: set[str]) -> str | None:
    text = f"{item_id} {description or ''}".lower().replace("_", " ")
    family = next((f for f, pattern in _FAMILIES if re.search(pattern, text)), None)
    if family is None:
        return None
    r = _ratings(text)
    if family == "switchgear":
        if re.search(r"\bmv\b|medium[- ]voltage", text) or r.get("v", 0) >= 1000:
            return "switchgear_mv"
        if re.search(r"\blv\b|low[- ]voltage", text) or 0 < r.get("v", 0) < 1000:
            return "switchgear_lv"
        return "switchgear_unspecified"
    if family == "transformer":
        if re.search(r"\bgsu\b|substation|power transformer|\blpt\b", text) or r.get("kva", 0) > 10000:
            return "transformer_power"
        if re.search(r"pad[- ]?mount|dry[- ]type|unit sub|distribution", text) or 0 < r.get("kva", 0) <= 10000:
            return "transformer_distribution"
        return "transformer_unspecified"
    return family if family in known or not known else family


def _comparable(item_rating: dict[str, float], row: _MarketRow) -> bool | None:
    """True/False if the row states a power rating comparable with the item's; None if either has none."""
    row_rating = _ratings(row.subtype)
    for unit in ("kva", "kw"):
        if unit in item_rating and unit in row_rating:
            ratio = row_rating[unit] / item_rating[unit]
            return 1 / CONFIG["size_factor"] <= ratio <= CONFIG["size_factor"]
    return None


# ---------- market summary ----------

def _months_before(day: date, months: int) -> date:
    y, m = divmod(day.year * 12 + day.month - 1 - months, 12)
    return date(y, m + 1, min(day.day, 28))


@dataclass
class _Market:
    typical: tuple[float | None, float | None]
    spread: tuple[float | None, float | None]
    rows: list[_MarketRow]
    groups: int
    stale: bool
    disagree: bool
    categories: list[str]
    size_note: str | None
    group_ranges: list[tuple[float | None, float | None]]  # each source's (low, high), for the percentiles


def _market(category: str, rows: list[_MarketRow], as_of: date, item_rating: dict[str, float]) -> _Market | None:
    usable = [r for r in rows if r.published <= as_of]
    chosen = [r for r in usable if r.category == category]
    cats = [category]
    if len({r.group for r in chosen}) < 2 and category in _FALLBACK:
        extra = [r for r in usable if r.category == _FALLBACK[category]]
        if extra:
            chosen, cats = chosen + extra, cats + [_FALLBACK[category]]
    if not chosen:
        return None
    size_note = None
    similar = [r for r in chosen if _comparable(item_rating, r)]
    rated = [r for r in chosen if _comparable(item_rating, r) is not None]
    if len({r.group for r in similar}) >= 2:
        size_note = f"Used the {len(similar)} figure(s) for a similar size (within {CONFIG['size_factor']:g}x)."
        chosen = similar
    elif rated:
        size_note = ("Published figures state other sizes (" + "; ".join(sorted({r.subtype for r in rated})) +
                     "); they were kept, but this size may differ.")
    cutoff = _months_before(as_of, CONFIG["stale_after_months"])
    fresh = [r for r in chosen if r.published >= cutoff]
    stale = len({r.group for r in fresh}) < 2
    if not stale:
        chosen = fresh
    by_group: dict[str, list[_MarketRow]] = defaultdict(list)
    for r in chosen:
        by_group[r.group].append(r)
    lows = [min(x.low for x in g if x.low is not None) for g in by_group.values() if any(x.low is not None for x in g)]
    highs = [max(x.high for x in g if x.high is not None) for g in by_group.values() if any(x.high is not None for x in g)]
    typ_low = round(statistics.median(lows), 1) if lows else None
    typ_high = round(statistics.median(highs), 1) if highs else None
    if typ_low is not None and typ_high is not None and typ_low > typ_high:
        typ_low, typ_high = typ_high, typ_low
    disagree = len(highs) >= 2 and max(highs) > CONFIG["disagree_ratio"] * min(highs)
    ranges = []
    for g in by_group.values():
        g_lows = [x.low for x in g if x.low is not None]
        g_highs = [x.high for x in g if x.high is not None]
        ranges.append((min(g_lows) if g_lows else None, max(g_highs) if g_highs else None))
    return _Market((typ_low, typ_high), (min(lows) if lows else None, max(highs) if highs else None),
                   sorted(chosen, key=lambda r: (r.published, r.row_id), reverse=True), len(by_group),
                   stale, disagree, cats, size_note, ranges)


# ---------- one prediction ----------

@dataclass
class _Quote:
    vendor_id: str | None
    low: float | None
    high: float | None
    text: str | None
    evidence: list[Evidence]
    checked: bool
    source: str  # "bid" or "open order PO-1"
    order_date: date | None
    counts_from_approval: bool | None


def _w(x: float | None) -> str:
    return "?" if x is None else f"{x:g}"


def _span(low: float | None, high: float | None) -> str:
    if low is None:
        return f"up to {_w(high)} weeks"
    if high is None:
        return f"at least {_w(low)} weeks"
    return f"{_w(low)} weeks" if low == high else f"{_w(low)}-{_w(high)} weeks"


def _history(orders: list[_Order], vendor_id: str | None, category: str | None, known: set[str]) -> History | None:
    past = [o for o in orders if o.received and o.order_date and o.received >= o.order_date
            and (vendor_id is None or o.vendor_id == vendor_id)
            and _category(o.item_id, o.description, known) == category]
    if not past:
        return None
    actual = [(o.received - o.order_date).days / 7 for o in past]
    late, overruns = 0, []
    for o, weeks in zip(past, actual):
        if o.high:
            overruns.append(weeks / o.high)
            late += (o.received - o.order_date).days > o.high * 7 + CONFIG["late_grace_days"]
    return History(vendor_id=vendor_id, orders=len(past), late=late, weeks_min=round(min(actual), 1),
                   weeks_max=round(max(actual), 1), worst_overrun=round(max(overruns), 3) if overruns else None,
                   po_ids=[o.po_id for o in past])


def _order_evidence(orders: list[_Order]) -> list[Evidence]:
    return [Evidence(doc_id=o.doc_id, file=o.file, page=o.line, quote=o.line_text,
                     verified=quote_found(o.line_text, o.line_text)) for o in orders]


def _market_evidence(rows: list[_MarketRow], market_path: str) -> list[Evidence]:
    return [Evidence(doc_id=f"MARKET-{r.row_id}", file=Path(market_path).name, page=r.line, quote=r.quote,
                     verified=quote_found(r.quote, r.line_text)) for r in rows]


@dataclass
class _StageRow:
    category: str
    stage: Literal["drawing_approval", "fabrication", "factory_test", "transit"]
    share_min: float
    share_max: float
    source_label: str
    note: str


def _load_stages(path: str) -> dict[str, list[_StageRow]]:
    """Load stage-driver shares from CSV at runtime (no hardcoded numbers)."""
    p = Path(path)
    if not p.exists():
        return {}
    out: dict[str, list[_StageRow]] = defaultdict(list)
    with p.open(newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            cat = (raw.get("category") or "").strip()
            stage = (raw.get("stage") or "").strip()
            if not cat or stage not in ("drawing_approval", "fabrication", "factory_test", "transit"):
                continue
            out[cat].append(
                _StageRow(
                    category=cat,
                    stage=stage,  # type: ignore[arg-type]
                    share_min=float(raw["share_min"]),
                    share_max=float(raw["share_max"]),
                    source_label=(raw.get("source_label") or "simulated").strip(),
                    note=(raw.get("note") or "").strip(),
                )
            )
    return dict(out)


_SQRT2 = math.sqrt(2.0)


def _percentiles(ranges: list[tuple[float | None, float | None]],
                 spread: float = 0.0) -> tuple[float, float, float] | None:
    """P10, P50, P90 of an equal mix of ranges, each read as evenly spread between its ends.

    A range with one end only ("up to 52 weeks") counts as that one value. Each source gets the same
    weight, so a source quoted on many pages doesn't count more than once.

    spread > 0 widens P10 and P90 for a source we haven't seen: each value of the mix is multiplied by a
    log-normal factor with this standard deviation (of the log). P50 stays the median of the plain mix.
    The value is chosen by agents/lead_time/calibrate.py on the market table alone.
    """
    parts = [(lo if lo is not None else hi, hi if hi is not None else lo) for lo, hi in ranges
             if lo is not None or hi is not None]
    if not parts:
        return None

    # Each range as 64 evenly spaced values (a single figure as itself), for the log-normal spread.
    grids = [[max(lo + (hi - lo) * (k + 0.5) / steps, 1e-9) for k in range(steps)]
             for lo, hi in parts for steps in [1 if hi == lo else 64]]

    def share_below(x: float, s: float) -> float:
        total = 0.0
        for (lo, hi), values in zip(parts, grids):
            if s <= 0:
                total += (1.0 if x >= hi else 0.0) if hi == lo else min(max((x - lo) / (hi - lo), 0.0), 1.0)
                continue
            # The chance that (a value evenly spread on lo-hi) x (a log-normal factor) is at most x:
            # the standard normal CDF of log(x / value) / s, i.e. 0.5 * erfc(-z / sqrt(2)).
            total += sum(0.5 * math.erfc(-(math.log(x / v) / s) / _SQRT2) for v in values) / len(values)
        return total / len(parts)

    def quantile(q: float, s: float) -> float:
        a = min(p[0] for p in parts) * (math.exp(-5 * s) if s > 0 else 1.0)
        b = max(p[1] for p in parts) * (math.exp(5 * s) if s > 0 else 1.0)
        for _ in range(60):  # bisection: the smallest x with share_below(x) >= q
            mid = (a + b) / 2
            a, b = (a, mid) if share_below(mid, s) >= q else (mid, b)
        return round(b, 1)

    p50 = quantile(0.5, 0.0)
    p10, p90 = min(quantile(0.1, spread), p50), max(quantile(0.9, spread), p50)
    return p10, p50, p90


def _build_stage_breakdown(
    category: str | None,
    p10: float | None,
    p90: float | None,
    stages_by_cat: dict[str, list[_StageRow]],
) -> list[StageDriver]:
    """Decompose the P10-P90 range into drawing approval, fabrication, factory test, and transit."""
    if p10 is None or p90 is None or not stages_by_cat:
        return []
    rows = stages_by_cat.get(category or "") or stages_by_cat.get("default") or []
    return [
        StageDriver(
            stage=r.stage,
            weeks_low=round(p10 * r.share_min, 1),
            weeks_high=round(p90 * r.share_max, 1),
            source_label=r.source_label,
            note=r.note,
        )
        for r in rows
    ]


def to_lead_time_map(output: AgentOutput[Result]) -> dict[str, tuple[float, float]]:
    """Export `{item_id: (p10_weeks, p90_weeks)}` for Delivery Risk and Product Discovery."""
    mapping: dict[str, tuple[float, float]] = {}
    for pred in output.result.predictions:
        lo = pred.p10_weeks if pred.p10_weeks is not None else pred.weeks_low
        hi = pred.p90_weeks if pred.p90_weeks is not None else pred.weeks_high
        if lo is not None and hi is not None:
            key = pred.vendor_id or pred.item_id
            mapping[key] = (lo, hi)
            mapping.setdefault(pred.item_id, (lo, hi))
    return mapping


def _predict(item_id: str, description: str | None, given_category: str | None, quote: _Quote | None,
             orders: list[_Order], market_rows: list[_MarketRow], known: set[str], inp: Input,
             as_of: date, stages_by_cat: dict[str, list[_StageRow]] | None = None,
             vendor_id: str | None = None) -> tuple[Prediction, Finding]:
    category = given_category or _category(item_id, description, known)
    cat_basis = "given" if given_category else "from item id/description" if category else "unknown"
    rating = _ratings(f"{item_id} {description or ''}")
    market = _market(category, market_rows, as_of, rating) if category else None
    vendor = (quote.vendor_id if quote and quote.vendor_id else None) or vendor_id
    vend_hist = _history(orders, vendor, category, known) if vendor else None
    cat_hist = _history(orders, None, category, known) if category else None
    drivers: list[str] = []
    evidence: list[Evidence] = []

    # What the market says.
    if category is None:
        drivers.append("Couldn't tell the equipment type from the item id or description; give `category`.")
    elif cat_basis != "given":
        drivers.append(f"Equipment type read as {category} from the item id/description.")
    if market:
        newest, oldest = market.rows[0].published_text, market.rows[-1].published_text
        drivers.append(f"Published figures: typically {_span(*market.typical)} ({market.groups} independent "
                       f"source(s), {oldest} to {newest}; full spread {_span(*market.spread)}).")
        if market.categories[1:]:
            drivers.append(f"Few figures for {category} itself, so figures that don't state the class "
                           f"({market.categories[1]}) were added.")
        if market.size_note:
            drivers.append(market.size_note)
        if market.stale:
            drivers.append(f"Fewer than two sources from the last {CONFIG['stale_after_months']} months; older "
                           "figures were used and may not reflect today's market.")
        if market.disagree:
            drivers.append("Sources disagree by more than 2x on the high end; the range is uncertain.")
        evidence += _market_evidence(market.rows, inp.market_path)
    elif category:
        drivers.append(f"No published figures for {category} in the market table.")

    q_range = None
    vs_market = "no_quote"
    if quote:
        evidence += quote.evidence
        if quote.checked and quote.high is not None:
            q_range = (quote.low if quote.low is not None else quote.high, quote.high)
            drivers.append(f"{quote.vendor_id or 'The vendor'} quotes {_span(*q_range)} ({quote.source}).")
        elif quote.high is not None:
            drivers.append(f"{quote.vendor_id or 'The vendor'}'s quoted {_span(quote.low, quote.high)} couldn't be "
                           "found in its document, so it wasn't used.")
        if quote.counts_from_approval:
            drivers.append("The quoted time counts from drawing approval, not from the order: the submittal "
                           "review time comes on top.")
    if q_range:
        typ_low, typ_high = market.typical if market else (None, None)
        if not market:
            vs_market = "no_market_data"
        elif typ_low is not None and q_range[1] < typ_low:
            vs_market = "shorter"
        elif market.spread[1] is not None and q_range[0] > market.spread[1]:
            vs_market = "longer"
        else:
            vs_market = "within"

    # The planning range.
    low = high = None
    confidence, status, needs_human = 0.2, "missing", True
    if q_range:
        low, high = q_range
        basis: Basis = "vendor_quote"
        confidence, status, needs_human = 0.85, "complies", False
        if vend_hist and vend_hist.worst_overrun and vend_hist.late:
            high = round(max(high, q_range[1] * vend_hist.worst_overrun), 1)
            basis = "vendor_quote_and_history"
            drivers.append(f"{vendor} delivered {vend_hist.late} of {vend_hist.orders} past order(s) more than a "
                           f"week past its quoted maximum (worst: {vend_hist.worst_overrun:.0%} of the quote), "
                           f"so the high end is raised to {_w(high)} weeks.")
            confidence, status, needs_human = 0.65, "deviates", True
        elif vend_hist:
            drivers.append(f"{vendor} delivered its {vend_hist.orders} past order(s) within a week of its quoted "
                           "maximum.")
            confidence = 0.9 if vend_hist.orders >= 2 else 0.85
        if vs_market == "shorter":
            high = max(high, market.typical[1] or high)
            basis = "vendor_quote_below_market"
            drivers.append(f"The quote is shorter than the market's typical shortest ({_w(market.typical[0])} "
                           f"weeks): ask the vendor to confirm the production slot in writing; until then plan "
                           f"for up to {_w(high)} weeks.")
            confidence, status, needs_human = min(confidence, 0.6), "deviates", True
        elif vs_market == "longer":
            drivers.append("The quote is longer than every published figure: ask whether a stock unit or an "
                           "earlier slot is available.")
            confidence = min(confidence, 0.8)
    elif market or (cat_hist and cat_hist.orders >= 2):
        status, needs_human = "unclear", True
        if market:
            low, high = market.typical
            basis = "market"
            confidence = {1: 0.4, 2: 0.5}.get(market.groups, 0.6)
            confidence -= 0.1 * (market.stale + market.disagree + bool(market.categories[1:]))
        else:
            basis = "own_history"
            confidence = 0.5
        if cat_hist and cat_hist.orders >= 2:
            low = cat_hist.weeks_min if low is None else min(low, cat_hist.weeks_min)
            high = cat_hist.weeks_max if high is None else max(high, cat_hist.weeks_max)
            basis = "market_and_own_history" if market else "own_history"
        drivers.append("No checked vendor quote: this is an estimate for planning, not a commitment. Ask "
                       "vendors for a quoted lead time.")
        confidence = round(max(confidence, 0.2), 2)
    else:
        basis = "none"
    if cat_hist:
        drivers.append(f"Our past orders for this type: {cat_hist.orders} received, taking "
                       f"{_span(cat_hist.weeks_min, cat_hist.weeks_max)} ({', '.join(cat_hist.po_ids)}).")
        evidence += _order_evidence([o for o in orders if o.po_id in cat_hist.po_ids])

    # Arrival dates + P10/P50/P90 + stage drivers.
    counts_from_approval = quote.counts_from_approval if quote else None
    evidence_thin = (
        basis in ("market", "own_history", "none")
        or (market is not None and (market.groups < 2 or market.stale or market.disagree))
    )
    p10 = p50 = p90 = None
    method = None
    if basis in ("market", "market_and_own_history") and market:
        ranges = list(market.group_ranges)
        if basis == "market_and_own_history" and cat_hist:
            ranges.append((cat_hist.weeks_min, cat_hist.weeks_max))
        pct = _percentiles(ranges, CONFIG["market_spread"])
        method = (f"Equal mix of the {len(ranges)} source range(s)"
                  f"{' and our order history' if basis == 'market_and_own_history' else ''}, each read as evenly "
                  "spread between its ends; a figure with one end only counts as that value. P10 and P90 are "
                  f"widened by a log-normal spread of {CONFIG['market_spread']:g} for sources not in the table, "
                  "chosen on the market table by leaving each source out (python -m agents.lead_time.calibrate).")
    elif low is not None and high is not None:
        pct = _percentiles([(low, high)])
        method = "The planning range read as evenly spread between its ends (as the schedule simulator does)."
    else:
        pct = None
    if pct:
        p10, p50, p90 = pct
    if pct and basis in ("market", "market_and_own_history"):
        # Plan for the calibrated P10-P90, never narrower than the sources' typical range.
        low, high = (p10 if low is None else min(low, p10)), (p90 if high is None else max(high, p90))
        drivers.append(f"Planning range {_span(low, high)}: published figures from other sources land inside "
                       "P10-P90 about 80% of the time when each source is left out in turn.")
    stage_breakdown = _build_stage_breakdown(category, p10, p90, stages_by_cat or {})

    order_date = (quote.order_date if quote and quote.order_date else None) or inp.order_date or as_of
    arrival = (None, None)
    if high is not None:
        start = order_date
        arrival = (start + timedelta(days=round((low if low is not None else 0) * 7)) if low is not None else None,
                   start + timedelta(days=round(high * 7)))

    prediction = Prediction(
        item_id=item_id, vendor_id=vendor, category=category, category_basis=cat_basis, basis=basis,
        weeks_low=low, weeks_high=high, p10_weeks=p10, p50_weeks=p50, p90_weeks=p90, percentile_method=method,
        evidence_thin=evidence_thin, stage_breakdown=stage_breakdown,
        order_date=order_date if high is not None else None,
        arrival_earliest=arrival[0], arrival_latest=arrival[1], counts_from_approval=counts_from_approval,
        quoted_weeks=q_range, quote_checked=(quote.checked if quote and quote.high is not None else None),
        quote_vs_market=vs_market, market_typical=market.typical if market else None,
        market_spread=market.spread if market else None, market_sources=market.groups if market else 0,
        market_newest=market.rows[0].published_text if market else None,
        market_oldest=market.rows[-1].published_text if market else None,
        market_categories=market.categories if market else [], history=vend_hist or cat_hist,
        drivers=drivers,
        sources=[SourceUsed(row_id=r.row_id, publisher=r.publisher, published=r.published_text, url=r.url,
                            quote=r.quote, weeks_low=r.low, weeks_high=r.high, subtype=r.subtype,
                            region=r.region, line=r.line) for r in (market.rows if market else [])],
        confidence=round(confidence, 2))

    who = f"{item_id} ({vendor})" if vendor else item_id
    if high is None:
        explanation = f"{who}: no quote, no order history and no published figures; ask vendors for a lead time."
    else:
        when = (f" If ordered {order_date}, it arrives {arrival[0] or '?'} to {arrival[1]}"
                f"{' after drawing approval is added' if counts_from_approval else ''}.")
        explanation = f"{who}: plan for {_span(low, high)}.{when} " + " ".join(drivers)
    finding = Finding(
        finding_id="", topic=f"{item_id}/{vendor}/lead_time" if vendor else f"{item_id}/lead_time",
        status=status, expected=f"market: {_span(*market.typical)}" if market else None,
        found=_span(*q_range) if q_range else None, explanation=explanation, confidence=prediction.confidence,
        needs_human=needs_human or prediction.confidence < THRESHOLD, evidence=evidence)
    return prediction, finding


# ---------- quotes from each input ----------

def _approval(text: str | None) -> bool | None:
    if not text:
        return None
    if _APPROVAL.search(text):
        return True
    return False if _FROM_ORDER.search(text) else None


def _leveler_quotes(payload: dict[str, Any]) -> list[tuple[str, _Quote]]:
    item = payload.get("item_id") or ""
    found = {f.get("topic"): f for f in payload.get("findings", [])}
    out = []
    for bid in (payload.get("result") or {}).get("bids", []):
        vendor = bid.get("vendor_id")
        f = found.get(f"{vendor}/lead_time") or {}
        ev = [Evidence(**e) for e in f.get("evidence", [])]
        checked = f.get("status") == "complies" and any(e.verified for e in ev)
        text = next((e.quote for e in ev if e.verified), None)
        out.append((item, _Quote(vendor, bid.get("lead_time_weeks_min"), bid.get("lead_time_weeks_max"), text,
                                 ev, checked, f"bid {Path(bid.get('file') or '').name}".strip(), None,
                                 _approval(text))))
    return out


def _request_quote(req: ItemRequest) -> _Quote | None:
    if req.quoted_weeks_max is None and req.quoted_weeks_min is None:
        return None
    high = req.quoted_weeks_max if req.quoted_weeks_max is not None else req.quoted_weeks_min
    ev, checked = [], False
    if req.quote and req.quote_path:
        doc = load(req.quote_path)
        page = next((i for i, text in enumerate(doc.pages, start=1) if quote_found(req.quote, text)), None)
        numbers = [n for n in (req.quoted_weeks_min, req.quoted_weeks_max) if n is not None]
        in_words = all(re.search(rf"(?<![\d.]){re.escape(f'{n:g}')}(?![\d.])", req.quote) for n in numbers)
        checked = page is not None and in_words
        ev = [Evidence(doc_id=doc.doc_id, file=doc.path.name, page=page, quote=req.quote, verified=page is not None)]
    return _Quote(req.vendor_id, req.quoted_weeks_min, high, req.quote, ev, checked,
                  f"quote in {Path(req.quote_path).name}" if req.quote_path else "quote without a document",
                  req.order_date, req.counts_from_approval if req.counts_from_approval is not None
                  else _approval(req.quote))


def _order_quote(o: _Order) -> _Quote:
    ev = _order_evidence([o])
    return _Quote(o.vendor_id or None, o.low, o.high, o.line_text, ev, o.high is not None,
                  f"open order {o.po_id}, {o.file} line {o.line}", o.order_date, None)


# ---------- run ----------

def run(inp: Input) -> AgentOutput[Result]:
    started = time.perf_counter()
    as_of = inp.as_of or date.today()
    market_rows, notes = _load_market(inp.market_path)
    stages_by_cat = _load_stages(inp.stages_path)
    known = {r.category for r in market_rows}
    orders: list[_Order] = []
    if inp.orders_path:
        orders += _load_orders(inp.orders_path)
    for path in inp.history_paths:
        orders += _load_orders(path)

    jobs: list[tuple[str, str | None, str | None, _Quote | None, str | None]] = []  # item, desc, cat, quote, vendor
    for req in inp.items:
        jobs.append((req.item_id, req.description, req.category, _request_quote(req), req.vendor_id))
    payloads = list(inp.bid_leveler_outputs) + [json.loads(Path(p).read_text(encoding="utf-8"))
                                                for p in inp.bid_leveler_output_paths]
    for payload in payloads:
        for item, quote in _leveler_quotes(payload):
            jobs.append((item, None, None, quote, quote.vendor_id))
    covered = {j[0] for j in jobs}
    open_orders = [o for o in orders if o.received is None and inp.orders_path
                   and Path(inp.orders_path).name == o.file and o.item_id not in covered]
    for o in open_orders:
        jobs.append((o.item_id, o.description or None, None, _order_quote(o), o.vendor_id or None))
    covered |= {o.item_id for o in open_orders}
    if inp.schedule_path:
        with open(inp.schedule_path, newline="", encoding="utf-8") as fh:
            for raw in csv.DictReader(fh):
                item = (raw.get("item_id") or "").strip()
                if item and item not in covered:
                    covered.add(item)
                    jobs.append((item, (raw.get("description") or "").strip() or None, None, None, None))
    if not jobs:
        raise ValueError("nothing to predict: give items, bid_leveler_outputs, orders_path or schedule_path")

    predictions, findings = [], []
    for item, description, category, quote, vid in jobs:
        p, f = _predict(item, description, category, quote, orders, market_rows, known, inp, as_of, stages_by_cat, vid)
        predictions.append(p)
        findings.append(f)
    for i, f in enumerate(findings, start=1):
        f.finding_id = f"LT-{i:03d}"

    lines = []
    for p in predictions:
        who = f"{p.item_id} ({p.vendor_id})" if p.vendor_id else p.item_id
        if p.weeks_high is None:
            lines.append(f"{who}: no data, ask vendors.")
        else:
            tag = {"vendor_quote": "quoted", "vendor_quote_and_history": "quoted, raised for the vendor's record",
                   "vendor_quote_below_market": "quote shorter than the market",
                   "market": "market estimate", "market_and_own_history": "market and our history",
                   "own_history": "our history"}[p.basis]
            lines.append(f"{who}: {_span(p.weeks_low, p.weeks_high)} ({tag}, confidence {p.confidence:.2f}).")
    summary = " ".join(lines + notes)
    result = Result(as_of=as_of, market_path=inp.market_path, predictions=predictions, summary=summary)
    item_label = ",".join(dict.fromkeys(p.item_id for p in predictions))
    return build_output("lead_time_predictor", inp.project_id, item_label, findings, result, started)


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python -m agents.lead_time.agent input.json")
        sys.exit(2)
    inp = Input.model_validate_json(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(run(inp).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
