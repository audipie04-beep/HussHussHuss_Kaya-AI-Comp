"""Post-award auditor (Expert 8). Written by Kasak; reviewed and extended by the team.

Checks what a supplier sends AFTER award against the signed purchase order. No AI model: every check
is a rule over the documents' own words, so it costs $0 and runs in well under a second. Run any check
on its own or all three together:

1. Order acknowledgment (PO vs. the supplier's order acknowledgment, OA):
   model number, quantities and unit prices, total price, added surcharges, ship date, lead time
   (both the number of weeks and when the clock starts), shipping terms, warranty, payment terms,
   PO number and supplier name. A PO term the OA leaves out is reported as "not confirmed", never
   as accepted.
2. Three-way invoice match (PO + delivery receipt + invoice), before paying:
   PO number and supplier on every document, billed <= received <= ordered quantities, unit prices,
   line and grand-total arithmetic, lines that are not on the PO, freight and tax, and invoice numbers
   already paid. An invoice whose lines or total can't be read is held, never approved.
3. Revision drift (spec compliance output for submittal Rev 0 vs. Rev 1):
   each requirement is resolved, still failing, regressed (passed in Rev 0, fails in Rev 1), newly
   failing, or dropped from Rev 1.

Documents can be text or PDF. Fields are read from "Label: value" lines; line items from either
"LINE: code | description | qty=1 | unit=$10.00 | total=$10.00" or a table row
"code  description  qty  unit price  amount". See agents/post_award_auditor/README.md.

Run: python -m agents.post_award_auditor.agent path/to/input.json
"""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from shared.documents import Document, load
from shared.proof import verify
from shared.schemas import AgentOutput, Evidence, Finding, build_output

CONFIG = {
    # Dollar tolerance for rounding only ($0.01). Any real difference goes to a person.
    "money_tolerance_usd": 0.01,
    # Any ship-date slip beyond this many days is a schedule deviation.
    "max_allowed_ship_slip_days": 0,
}

OverallVerdict = Literal["approved", "hold_for_review", "dispute"]
PaymentAction = Literal["approve_payment", "hold_payment", "dispute", "not_applicable"]
DriftKind = Literal["resolved", "still_failing", "regressed", "unchanged_pass", "new_item", "newly_failing", "dropped"]
FAILING = ("deviates", "missing", "unclear")

# PO terms the order acknowledgment must confirm. A term on the PO that the OA leaves out is "not confirmed".
OA_TERMS = ("model_number", "total_price", "ship_date", "lead_time", "incoterms", "warranty", "payment_terms")


class Input(BaseModel):
    project_id: str = "alpha"
    item_id: str | None = None  # for the output envelope; the documents decide what is checked
    vendor_id: str | None = None  # defaults to the supplier named in the documents
    # Check 1: PO vs. supplier order acknowledgment
    po_path: str | None = None
    acknowledgment_path: str | None = None
    # Check 2: three-way invoice match (po_path + receipt_path + invoice_path)
    receipt_path: str | None = None
    invoice_path: str | None = None
    paid_invoice_ids: list[str] = Field(default_factory=list)
    # Check 3: revision drift (spec compliance outputs for Rev 0 and Rev 1)
    rev0_spec_path: str | None = None
    rev1_spec_path: str | None = None
    rev0_spec_output: dict[str, Any] | None = None
    rev1_spec_output: dict[str, Any] | None = None


class Discrepancy(BaseModel):
    category: Literal["acknowledgment", "invoice", "revision"]
    field: str
    severity: Literal["critical", "high", "medium", "info"]
    expected: str | None = None
    found: str | None = None
    dollar_impact_usd: float | None = None
    days_impact: int | None = None
    summary: str


class RevisionItem(BaseModel):
    topic: str
    rev0_status: str | None
    rev1_status: str | None
    kind: DriftKind
    detail: str


class Result(BaseModel):
    vendor_id: str
    verdict: OverallVerdict
    payment_action: PaymentAction = "not_applicable"
    checks_run: list[str] = Field(default_factory=list)
    # Money at stake on the invoice (disputed or held) if the invoice check ran, else the OA price change.
    dollar_variance_usd: float = 0.0
    oa_price_change_usd: float | None = None  # OA total minus PO total
    invoice_amount_in_question_usd: float | None = None  # invoice dollars disputed or held
    ship_slip_days: int | None = None
    discrepancies: list[Discrepancy] = Field(default_factory=list)
    revision_changes: list[RevisionItem] = Field(default_factory=list)
    resolved_count: int = 0
    still_failing_count: int = 0
    regressed_count: int = 0
    summary: str = ""


# ---------- reading the documents, with exact page and line quotes ----------

@dataclass
class _FieldHit:
    value: str
    page: int
    quote: str
    doc_id: str
    file: str


@dataclass
class _LineItem:
    code: str
    description: str
    qty: float
    unit_price: float
    line_total: float
    page: int
    quote: str
    doc_id: str
    file: str


_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "vendor": ("vendor", "supplier", "seller", "vendor name", "supplier name", "sold by", "remit to"),
    "po_number": ("po number", "po #", "po no", "po no.", "purchase order", "purchase order number", "purchase order no",
                  "purchase order no.", "po id", "po ref", "po reference", "customer po", "customer po number",
                  "customer po no", "customer po no.", "customer po #", "your po", "your po number", "buyer po number"),
    "invoice_number": ("invoice number", "invoice #", "invoice no", "invoice no.", "invoice id"),
    "model_number": ("model number", "model", "model no", "model no.", "part number", "catalog number"),
    "subtotal": ("subtotal", "sub-total", "equipment subtotal"),
    "freight": ("freight", "shipping", "delivery charge", "freight charge"),
    "tax": ("tax", "sales tax", "gst", "vat"),
    "surcharge": ("surcharge", "copper surcharge", "metals surcharge", "tariff", "tariff surcharge", "expediting fee",
                  "adder", "price adjustment", "escalation"),
    "total_price": ("total price", "grand total", "invoice total", "total amount", "po total", "total", "amount due",
                    "total due"),
    "ship_date": ("ship date", "promised ship date", "delivery date", "estimated ship date", "scheduled ship date"),
    "lead_time": ("lead time", "delivery lead time"),
    "incoterms": ("incoterms", "fob", "freight terms", "shipping terms", "delivery terms"),
    "warranty": ("warranty", "warranty period", "warranty terms"),
    "payment_terms": ("payment terms", "terms", "payment"),
}
_ALIAS_TO_KEY = {alias: key for key, aliases in _KEY_ALIASES.items() for alias in aliases}

_MONEY = r"\$?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?"
# "LINE: SWGR-480V-01 | 480V Switchgear | qty=2 | unit=$71,000.00 | total=$142,000.00"
_LINE_RE = re.compile(
    r"^LINE:\s*(?P<code>[^|]+?)\s*\|\s*(?P<desc>[^|]+?)\s*\|\s*qty=(?P<qty>[\d.,]+)"
    rf"\s*\|\s*unit=(?P<unit>{_MONEY})\s*\|\s*total=(?P<total>{_MONEY})\s*$",
    re.IGNORECASE,
)
# A table row: "SWGR-480V-01   480V 2000A switchgear lineup   1   $189,900.00   $189,900.00".
# The code needs a digit or a dash so ordinary words ("Total") are not read as items.
_TABLE_RE = re.compile(
    r"^(?P<code>(?=[A-Za-z0-9-]*[\d-])[A-Za-z0-9][A-Za-z0-9-]{2,})\s+(?P<desc>.+?)\s+(?P<qty>\d+(?:\.\d+)?)"
    rf"\s+(?P<unit>{_MONEY})\s+(?P<total>{_MONEY})\s*$"
)
_LABEL_RE = re.compile(r"^(?P<key>[A-Za-z][A-Za-z .#/&-]{0,40}?)\s*(?::|\.{3,}|\t)\s*(?P<val>.+)$")
_MONEY_RE = re.compile(r"-?\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?")
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_AMBIG_DATE_RE = re.compile(r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b")
_APPROVAL_CLOCK_RE = re.compile(r"(?:drawing|submittal)s?\s+approval|approved\s+(?:drawings|submittals)|release\s+for\s+manufactur", re.IGNORECASE)
_ARO_CLOCK_RE = re.compile(r"\baro\b|after\s+receipt\s+of\s+(?:order|po)|from\s+(?:po|order)", re.IGNORECASE)
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
              "ten": 10, "twelve": 12, "eighteen": 18, "twenty-four": 24, "thirty-six": 36}


def _parse_money(text: str | None) -> float | None:
    if not text:
        return None
    m = _MONEY_RE.search(text)
    if not m:
        return None
    whole = m.group(1).replace(",", "")
    frac = f".{m.group(2)}" if m.group(2) else ""
    sign = -1.0 if text.strip().startswith("-") else 1.0
    return round(sign * float(whole + frac), 2)


def _parse_iso_date(text: str | None) -> tuple[date | None, bool]:
    """Return (date, is_ambiguous). Never guesses DD-MM-YYYY vs MM-DD-YYYY."""
    if not text:
        return None, False
    m = _ISO_DATE_RE.search(text)
    if m:
        try:
            return date.fromisoformat(m.group(1)), False
        except ValueError:
            return None, True
    if _AMBIG_DATE_RE.search(text):
        return None, True
    return None, False


def _weeks(text: str) -> tuple[float, float] | None:
    """(min, max) weeks from "26 weeks", "28 to 30 weeks", "28-30 wks". Days are converted to weeks."""
    t = text.lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*(weeks?|wks?|days?)", t) or \
        re.search(r"(\d+(?:\.\d+)?)()\s*(weeks?|wks?|days?)", t)
    if not m:
        return None
    lo = float(m.group(1))
    hi = float(m.group(2)) if m.group(2) else lo
    if m.group(3).startswith("day"):
        lo, hi = lo / 7, hi / 7
    return lo, hi


def _months(text: str) -> float | None:
    """Warranty length in months from "5 years", "Five (5) years", "18 months", "1 yr"."""
    t = text.lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*\)?\s*(years?|yrs?|months?|mos?)\b", t)
    if m:
        n, unit = float(m.group(1)), m.group(2)
    else:
        m = re.search(r"\b(" + "|".join(_NUM_WORDS) + r")\s*(years?|yrs?|months?|mos?)\b", t)
        if not m:
            return None
        n, unit = float(_NUM_WORDS[m.group(1)]), m.group(2)
    return n * 12 if unit.startswith(("y", "yr")) else n


def _signed(x: float) -> str:
    return f"{'+' if x >= 0 else '-'}${abs(x):,.2f}"


def _norm_text(s: str) -> str:
    """Case, spacing and punctuation don't matter ("F.O.B. origin" == "FOB Origin"); decimal points in numbers do."""
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", "", s.lower())
    return re.sub(r"[^a-z0-9%$.]+", " ", s).strip()


def _norm_id(s: str) -> str:
    """PO and invoice numbers: case, spaces and punctuation don't matter ("PO-2026-0481" == "po 2026 0481")."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _norm_vendor(s: str) -> str:
    s = re.sub(r"\(.*?\)", " ", s.lower())
    s = re.sub(r"\b(inc|llc|ltd|co|corp|corporation|company|the)\b\.?", " ", s)
    return re.sub(r"[^a-z0-9]", "", s)


def _charge_name(hit: _FieldHit) -> str:
    """"Copper Surcharge: $4,970.00" -> "copper surcharge"."""
    return _norm_text(re.split(r":|\.{3,}|\t", hit.quote)[0])


def _extract(doc: Document) -> tuple[dict[str, _FieldHit], list[_LineItem], list[_FieldHit]]:
    """Fields (first "Label: value" for each field), line items, and every surcharge-like line."""
    fields: dict[str, _FieldHit] = {}
    items: list[_LineItem] = []
    surcharges: list[_FieldHit] = []
    for page_num, page_text in enumerate(doc.pages, start=1):
        for raw_line in page_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            lm = _LINE_RE.match(line) or _TABLE_RE.match(line)
            if lm:
                items.append(_LineItem(
                    code=lm.group("code").strip(), description=lm.group("desc").strip(),
                    qty=float(lm.group("qty").replace(",", "")),
                    unit_price=_parse_money(lm.group("unit")) or 0.0,
                    line_total=_parse_money(lm.group("total")) or 0.0,
                    page=page_num, quote=line, doc_id=doc.doc_id, file=doc.path.name,
                ))
                continue
            lab = _LABEL_RE.match(line)
            if not lab:
                continue
            key = _ALIAS_TO_KEY.get(re.sub(r"\s+", " ", lab.group("key")).strip().lower())
            val = lab.group("val").strip()
            if not key or not val:
                continue
            hit = _FieldHit(value=val, page=page_num, quote=line, doc_id=doc.doc_id, file=doc.path.name)
            if key == "surcharge":
                surcharges.append(hit)
            fields.setdefault(key, hit)
    return fields, items, surcharges


def _ev(hit: _FieldHit | _LineItem) -> Evidence:
    return Evidence(doc_id=hit.doc_id, file=hit.file, page=hit.page, quote=hit.quote)


class _Report:
    """Collects findings and discrepancies so every check reads the same way."""

    def __init__(self) -> None:
        self.findings: list[Finding] = []
        self.discrepancies: list[Discrepancy] = []

    def ok(self, topic: str, expected: str | None, found: str | None, why: str, evidence: list[Evidence]) -> None:
        self.findings.append(Finding(finding_id="", topic=topic, status="complies", expected=expected, found=found,
                                     explanation=why, confidence=1.0, needs_human=False, evidence=evidence))

    def flag(self, category: str, field: str, topic: str, severity: str, expected: str | None, found: str | None,
             why: str, evidence: list[Evidence], status: str = "deviates", dollars: float | None = None,
             days: int | None = None, confidence: float = 1.0) -> None:
        self.findings.append(Finding(finding_id="", topic=topic, status=status, expected=expected, found=found,
                                     explanation=why, confidence=confidence, needs_human=True, evidence=evidence))
        self.discrepancies.append(Discrepancy(category=category, field=field, severity=severity, expected=expected,
                                              found=found, dollar_impact_usd=dollars, days_impact=days, summary=why))


def _check_same_po(rep: _Report, category: str, po_f: dict[str, _FieldHit], other_f: dict[str, _FieldHit],
                   label: str) -> None:
    """The document must quote the PO's number, and come from the PO's supplier when both name one."""
    po_no, other_no = po_f.get("po_number"), other_f.get("po_number")
    if po_no and other_no:
        if _norm_id(po_no.value) == _norm_id(other_no.value):
            rep.ok(f"{category}_po_number", po_no.value, other_no.value, f"The {label} quotes the PO number {po_no.value}.",
                   [_ev(po_no), _ev(other_no)])
        else:
            rep.flag(category, "po_number", f"{category}_po_number", "critical", po_no.value, other_no.value,
                     f"The {label} quotes PO {other_no.value}, not {po_no.value}: it may belong to another order.",
                     [_ev(po_no), _ev(other_no)])
    elif po_no:
        rep.flag(category, "po_number", f"{category}_po_number", "medium", po_no.value, None,
                 f"The {label} does not quote a PO number, so it can't be tied to PO {po_no.value}.",
                 [_ev(po_no)], status="missing")
    po_v, other_v = po_f.get("vendor"), other_f.get("vendor")
    if po_v and other_v and _norm_vendor(po_v.value) != _norm_vendor(other_v.value):
        rep.flag(category, "vendor", f"{category}_vendor", "critical", po_v.value, other_v.value,
                 f"The {label} is from {other_v.value}, but the PO was placed with {po_v.value}.",
                 [_ev(po_v), _ev(other_v)])


# ---------- Check 1: PO vs. order acknowledgment ----------

def _audit_acknowledgment(po_doc: Document, oa_doc: Document, rep: _Report) -> tuple[float | None, int | None]:
    po_f, po_lines, po_sur = _extract(po_doc)
    oa_f, oa_lines, oa_sur = _extract(oa_doc)
    price_change: float | None = None
    ship_slip: int | None = None
    cat = "acknowledgment"

    _check_same_po(rep, cat, po_f, oa_f, "order acknowledgment")

    # Silence is not acceptance: every PO term the OA leaves out is "not confirmed".
    for term in OA_TERMS:
        if term in po_f and term not in oa_f:
            p = po_f[term]
            rep.flag(cat, term, f"oa_{term}", "medium", p.value, None,
                     f"The order acknowledgment does not confirm the PO's {term.replace('_', ' ')} ({p.value}). "
                     "Ask the supplier to confirm it in writing.", [_ev(p)], status="missing")

    # Model number: exact match (a one-letter change can be a different product, e.g. aluminum bus).
    if "model_number" in po_f and "model_number" in oa_f:
        p, o = po_f["model_number"], oa_f["model_number"]
        if _norm_id(p.value) == _norm_id(o.value):
            rep.ok("oa_model_number", p.value, o.value, f"The OA confirms model {o.value}.", [_ev(p), _ev(o)])
        else:
            rep.flag(cat, "model_number", "oa_model_number", "critical", p.value, o.value,
                     f"Model changed: the PO orders {p.value}, the OA confirms {o.value}.", [_ev(p), _ev(o)])

    # Line items on the OA: quantity and unit price against the PO.
    po_by_code = {_norm_id(li.code): li for li in po_lines}
    for li in oa_lines:
        p = po_by_code.get(_norm_id(li.code))
        if p is None:
            rep.flag(cat, f"line:{li.code}", f"oa_extra_line_{li.code}", "high", "not on the PO",
                     f"{li.code} ${li.line_total:,.2f}", f"The OA adds a line that is not on the PO: {li.description}.",
                     [_ev(li)], dollars=li.line_total)
            continue
        if abs(li.qty - p.qty) > 1e-6 or li.unit_price > p.unit_price + CONFIG["money_tolerance_usd"]:
            rep.flag(cat, f"line:{li.code}", f"oa_line_{li.code}", "high",
                     f"{p.qty:g} @ ${p.unit_price:,.2f}", f"{li.qty:g} @ ${li.unit_price:,.2f}",
                     f"The OA changes {li.code} from {p.qty:g} @ ${p.unit_price:,.2f} to {li.qty:g} @ ${li.unit_price:,.2f}.",
                     [_ev(p), _ev(li)], dollars=round(li.qty * li.unit_price - p.qty * p.unit_price, 2))
        else:
            rep.ok(f"oa_line_{li.code}", f"{p.qty:g} @ ${p.unit_price:,.2f}", f"{li.qty:g} @ ${li.unit_price:,.2f}",
                   f"The OA confirms {li.code} quantity and unit price.", [_ev(p), _ev(li)])

    # Total price.
    if "total_price" in po_f and "total_price" in oa_f:
        p, o = po_f["total_price"], oa_f["total_price"]
        pv, ov = _parse_money(p.value), _parse_money(o.value)
        if pv is None or ov is None:
            rep.flag(cat, "total_price", "oa_total_price", "medium", p.value, o.value,
                     "A total price could not be read as a dollar amount.", [_ev(p), _ev(o)], status="unclear",
                     confidence=0.5)
        else:
            price_change = round(ov - pv, 2)
            if abs(price_change) <= CONFIG["money_tolerance_usd"]:
                rep.ok("oa_total_price", f"${pv:,.2f}", f"${ov:,.2f}", "The OA total matches the PO.", [_ev(p), _ev(o)])
            else:
                pct = price_change / pv * 100 if pv else 0.0
                rep.flag(cat, "total_price", "oa_total_price", "critical", f"${pv:,.2f}", f"${ov:,.2f}",
                         f"The OA total is ${ov:,.2f}, {_signed(price_change)} ({pct:+.1f}%) "
                         f"against the PO's ${pv:,.2f}.", [_ev(p), _ev(o)], dollars=price_change)

    # Surcharges and adders the PO doesn't have (each one, not just the first).
    po_sur_names = {_charge_name(h) for h in po_sur}
    for s in oa_sur:
        name = _charge_name(s)
        if name in po_sur_names:
            continue
        rep.flag(cat, "surcharge", f"oa_surcharge_{name.replace(' ', '_')}", "critical", "not on the PO", s.value,
                 f"The OA adds a charge the PO does not have: {s.quote}", [_ev(s)], dollars=_parse_money(s.value))

    # Ship date (dates must be YYYY-MM-DD; other formats are never guessed).
    if "ship_date" in po_f and "ship_date" in oa_f:
        p, o = po_f["ship_date"], oa_f["ship_date"]
        pd_, pa = _parse_iso_date(p.value)
        od, oa_amb = _parse_iso_date(o.value)
        if pa or oa_amb or pd_ is None or od is None:
            rep.flag(cat, "ship_date", "oa_ship_date", "medium", p.value, o.value,
                     "A ship date is not in YYYY-MM-DD form, so it was not compared. Check it by hand.",
                     [_ev(p), _ev(o)], status="unclear", confidence=0.5)
        else:
            ship_slip = (od - pd_).days
            if ship_slip <= CONFIG["max_allowed_ship_slip_days"]:
                rep.ok("oa_ship_date", str(pd_), str(od), f"The OA ship date {od} meets the PO's {pd_}.", [_ev(p), _ev(o)])
            else:
                rep.flag(cat, "ship_date", "oa_ship_date", "high", str(pd_), str(od),
                         f"Ship date moved from {pd_} to {od}: {ship_slip} days later.", [_ev(p), _ev(o)], days=ship_slip)

    # Lead time: when the clock starts, and how many weeks.
    if "lead_time" in po_f and "lead_time" in oa_f:
        p, o = po_f["lead_time"], oa_f["lead_time"]
        flagged = False
        if _ARO_CLOCK_RE.search(p.value) and _APPROVAL_CLOCK_RE.search(o.value):
            flagged = True
            rep.flag(cat, "lead_time_clock", "oa_lead_time_clock", "high", p.value, o.value,
                     f"The lead-time clock moved: the PO counts from the order ('{p.value}'), the OA from drawing "
                     f"approval ('{o.value}'), which adds the approval time on top.", [_ev(p), _ev(o)])
        pw, ow = _weeks(p.value), _weeks(o.value)
        if pw and ow and ow[1] > pw[1] + 1e-6:
            flagged = True
            extra = round((ow[1] - pw[1]) * 7)
            rep.flag(cat, "lead_time_weeks", "oa_lead_time_weeks", "high", p.value, o.value,
                     f"The OA lead time is longer: up to {ow[1]:g} weeks against the PO's {pw[1]:g} (+{extra} days).",
                     [_ev(p), _ev(o)], days=extra)
        elif not (pw and ow) and _norm_text(p.value) != _norm_text(o.value):
            flagged = True
            rep.flag(cat, "lead_time", "oa_lead_time", "medium", p.value, o.value,
                     "The lead time is worded differently and could not be compared in weeks. Check it by hand.",
                     [_ev(p), _ev(o)], status="unclear", confidence=0.5)
        if not flagged:
            rep.ok("oa_lead_time", p.value, o.value, "The OA lead time is no longer than the PO's.", [_ev(p), _ev(o)])

    # Warranty: compare the length, so "5 years" and "Five (5) years" match.
    if "warranty" in po_f and "warranty" in oa_f:
        p, o = po_f["warranty"], oa_f["warranty"]
        pm, om = _months(p.value), _months(o.value)
        if pm is not None and om is not None:
            if om + 1e-6 < pm:
                rep.flag(cat, "warranty", "oa_warranty", "high", p.value, o.value,
                         f"Warranty cut from {pm:g} to {om:g} months.", [_ev(p), _ev(o)])
            else:
                rep.ok("oa_warranty", p.value, o.value, f"The OA warranty ({om:g} months) is at least the PO's.",
                       [_ev(p), _ev(o)])
        elif _norm_text(p.value) == _norm_text(o.value):
            rep.ok("oa_warranty", p.value, o.value, "The OA confirms the PO warranty.", [_ev(p), _ev(o)])
        else:
            rep.flag(cat, "warranty", "oa_warranty", "medium", p.value, o.value,
                     "The warranty is worded differently and its length could not be compared. Check it by hand.",
                     [_ev(p), _ev(o)], status="unclear", confidence=0.5)

    # Shipping terms and payment terms: wording must match (spacing, case and punctuation ignored).
    for term, label, sev in (("incoterms", "shipping terms", "high"), ("payment_terms", "payment terms", "medium")):
        if term in po_f and term in oa_f:
            p, o = po_f[term], oa_f[term]
            if _norm_text(p.value) == _norm_text(o.value):
                rep.ok(f"oa_{term}", p.value, o.value, f"The OA confirms the PO {label}.", [_ev(p), _ev(o)])
            else:
                rep.flag(cat, term, f"oa_{term}", sev, p.value, o.value,
                         f"The {label} changed: the PO says '{p.value}', the OA says '{o.value}'.", [_ev(p), _ev(o)])

    return price_change, ship_slip


# ---------- Check 2: three-way invoice match (PO + delivery receipt + invoice) ----------

def _audit_three_way_invoice(po_doc: Document, receipt_doc: Document, invoice_doc: Document,
                             paid_invoice_ids: list[str], rep: _Report) -> tuple[PaymentAction, float]:
    po_f, po_lines, po_sur = _extract(po_doc)
    rc_f, rc_lines, _ = _extract(receipt_doc)
    inv_f, inv_lines, inv_sur = _extract(invoice_doc)
    cat = "invoice"
    n_before = len(rep.discrepancies)
    at_stake = 0.0
    dispute = hold = False

    _check_same_po(rep, cat, po_f, inv_f, "invoice")
    _check_same_po(rep, cat, po_f, rc_f, "delivery receipt")

    # Duplicate invoice, or no invoice number at all (then a duplicate can't be ruled out).
    inv_no = inv_f.get("invoice_number")
    if inv_no is None:
        hold = True
        rep.flag(cat, "invoice_number", "invoice_number", "medium", "an invoice number", None,
                 "The invoice has no invoice number, so it can't be checked against invoices already paid.",
                 [], status="missing", confidence=0.6)
    elif _norm_id(inv_no.value) in {_norm_id(p) for p in paid_invoice_ids}:
        dispute = True
        rep.flag(cat, "invoice_number", "invoice_duplicate_check", "critical", "an invoice not yet paid", inv_no.value,
                 f"Invoice {inv_no.value} is already in the paid list. Do not pay it twice.", [_ev(inv_no)])

    # Nothing readable means nothing verified: hold, never approve.
    if not inv_lines:
        hold = True
        rep.flag(cat, "line_items", "invoice_line_items", "high", "line items with qty, unit price and amount", None,
                 "No line items could be read from the invoice, so quantities and prices were not checked. "
                 "Check it by hand or supply a text version.", [], status="unclear", confidence=0.3)
    if not po_lines and inv_lines:
        hold = True
        rep.flag(cat, "line_items", "po_line_items", "high", "PO line items", None,
                 "No line items could be read from the PO, so the invoice lines could not be matched.",
                 [], status="unclear", confidence=0.3)

    po_by_code = {_norm_id(li.code): li for li in po_lines}
    rc_by_code = {_norm_id(li.code): li for li in rc_lines}
    lines_sum = 0.0
    for li in inv_lines:
        lines_sum += li.line_total
        expected_line = round(li.qty * li.unit_price, 2)
        if abs(li.line_total - expected_line) > CONFIG["money_tolerance_usd"]:
            dispute = True
            diff = round(li.line_total - expected_line, 2)
            at_stake += abs(diff)
            rep.flag(cat, f"line_math:{li.code}", f"invoice_line_math_{li.code}", "critical",
                     f"${expected_line:,.2f} ({li.qty:g} x ${li.unit_price:,.2f})", f"${li.line_total:,.2f}",
                     f"Arithmetic error on {li.code}: {li.qty:g} x ${li.unit_price:,.2f} is ${expected_line:,.2f}, "
                     f"not ${li.line_total:,.2f}.", [_ev(li)], dollars=diff)
        if not po_lines:
            continue
        p = po_by_code.get(_norm_id(li.code))
        r = rc_by_code.get(_norm_id(li.code))
        if p is None:
            dispute = True
            at_stake += li.line_total
            rep.flag(cat, f"unapproved_line:{li.code}", f"invoice_unapproved_line_{li.code}", "critical", "not on the PO",
                     f"{li.code} ${li.line_total:,.2f}",
                     f"The invoice bills '{li.description}' (${li.line_total:,.2f}), which is not on the PO.",
                     [_ev(li)], dollars=li.line_total)
            continue
        ok = True
        if li.unit_price > p.unit_price + CONFIG["money_tolerance_usd"]:
            ok, dispute = False, True
            diff = round((li.unit_price - p.unit_price) * li.qty, 2)
            at_stake += diff
            rep.flag(cat, f"unit_price:{li.code}", f"invoice_unit_price_{li.code}", "critical",
                     f"${p.unit_price:,.2f}", f"${li.unit_price:,.2f}",
                     f"Overcharge on {li.code}: ${li.unit_price:,.2f} per unit against the PO's ${p.unit_price:,.2f} (+${diff:,.2f}).",
                     [_ev(p), _ev(li)], dollars=diff)
        if li.qty > p.qty + 1e-6:
            ok, dispute = False, True
            amt = round((li.qty - p.qty) * li.unit_price, 2)
            at_stake += amt
            rep.flag(cat, f"quantity_vs_po:{li.code}", f"invoice_qty_vs_po_{li.code}", "critical",
                     f"<= {p.qty:g} ordered", f"{li.qty:g} billed",
                     f"Billed {li.qty:g} of {li.code} but only {p.qty:g} were ordered (${amt:,.2f}).",
                     [_ev(p), _ev(li)], dollars=amt)
        received = r.qty if r is not None else 0.0
        if li.qty > received + 1e-6:
            ok, hold = False, True
            amt = round((li.qty - received) * li.unit_price, 2)
            at_stake += amt
            evs = [_ev(p), _ev(li)] + ([_ev(r)] if r else [])
            rep.flag(cat, f"quantity:{li.code}", f"invoice_qty_vs_receipt_{li.code}", "critical",
                     f"<= {received:g} received", f"{li.qty:g} billed",
                     f"Billed {li.qty:g} of {li.code}, but the delivery receipt shows {received:g} received. "
                     f"Hold ${amt:,.2f} until the rest arrives.", evs, dollars=amt)
        if r is not None and r.qty > p.qty + 1e-6:
            ok = False
            rep.flag(cat, f"over_shipment:{li.code}", f"receipt_over_shipment_{li.code}", "medium",
                     f"<= {p.qty:g} ordered", f"{r.qty:g} received",
                     f"The receipt shows {r.qty:g} of {li.code} but only {p.qty:g} were ordered.", [_ev(p), _ev(r)])
        if ok:
            rep.ok(f"invoice_3way_match_{li.code}", f"{p.qty:g} ordered @ ${p.unit_price:,.2f}",
                   f"{received:g} received, {li.qty:g} billed @ ${li.unit_price:,.2f}",
                   f"Three-way match for {li.code}: quantity, receipt and unit price agree with the PO.",
                   [_ev(p), _ev(li)] + ([_ev(r)] if r else []))

    # Surcharges on the invoice that the PO doesn't have.
    po_sur_names = {_charge_name(h) for h in po_sur}
    for s in inv_sur:
        if _charge_name(s) in po_sur_names:
            continue
        dispute = True
        amt = _parse_money(s.value) or 0.0
        at_stake += amt
        rep.flag(cat, "surcharge", "invoice_surcharge", "critical", "not on the PO", s.value,
                 f"The invoice adds a charge the PO does not have: {s.quote}", [_ev(s)], dollars=amt)

    freight = _parse_money(inv_f["freight"].value) if "freight" in inv_f else 0.0
    tax = _parse_money(inv_f["tax"].value) if "tax" in inv_f else 0.0
    po_freight = _parse_money(po_f["freight"].value) if "freight" in po_f else 0.0
    po_tax = _parse_money(po_f["tax"].value) if "tax" in po_f else 0.0  # a PO with no tax line allows none
    if (freight or 0.0) > (po_freight or 0.0) + CONFIG["money_tolerance_usd"]:
        dispute = True
        diff = round((freight or 0.0) - (po_freight or 0.0), 2)
        at_stake += diff
        rep.flag(cat, "freight", "invoice_freight", "high", f"${po_freight or 0.0:,.2f}", f"${freight:,.2f}",
                 f"The invoice charges ${freight:,.2f} freight; the PO allows ${po_freight or 0.0:,.2f}.",
                 [_ev(inv_f["freight"])] + ([_ev(po_f["freight"])] if "freight" in po_f else []), dollars=diff)
    if (tax or 0.0) > (po_tax or 0.0) + CONFIG["money_tolerance_usd"]:
        hold = True
        po_says = f"shows ${po_tax:,.2f}" if "tax" in po_f else "has no tax line"
        rep.flag(cat, "tax", "invoice_tax", "medium", f"${po_tax or 0.0:,.2f}", f"${tax:,.2f}",
                 f"The invoice adds ${tax:,.2f} tax; the PO {po_says}. Tax may be owed, so a person should confirm.",
                 [_ev(inv_f["tax"])] + ([_ev(po_f["tax"])] if "tax" in po_f else []), status="unclear",
                 dollars=round((tax or 0.0) - (po_tax or 0.0), 2), confidence=0.6)

    # Grand total = lines + surcharges + freight + tax.
    tot = inv_f.get("total_price")
    if tot is None:
        hold = True
        rep.flag(cat, "grand_total", "invoice_total", "medium", "an invoice total", None,
                 "The invoice has no total that could be read.", [], status="missing", confidence=0.5)
    elif inv_lines:
        inv_total = _parse_money(tot.value)
        expected = round(lines_sum + sum(_parse_money(s.value) or 0.0 for s in inv_sur) + (freight or 0.0) + (tax or 0.0), 2)
        if inv_total is not None and abs(inv_total - expected) > CONFIG["money_tolerance_usd"]:
            dispute = True
            diff = round(inv_total - expected, 2)
            at_stake += abs(diff)
            rep.flag(cat, "grand_total", "invoice_grand_total_math", "critical", f"${expected:,.2f}", f"${inv_total:,.2f}",
                     f"The invoice total says ${inv_total:,.2f}, but its lines, charges, freight and tax add up to "
                     f"${expected:,.2f}.", [_ev(tot)], dollars=diff)

    if dispute or any(d.severity == "critical" for d in rep.discrepancies[n_before:]):
        action: PaymentAction = "dispute"
    elif hold or len(rep.discrepancies) > n_before:
        action = "hold_payment"
    else:
        action = "approve_payment"
    return action, round(at_stake, 2)


# ---------- Check 3: revision drift (spec compliance Rev 0 vs. Rev 1) ----------

def _audit_revision_drift(rev0: dict[str, Any], rev1: dict[str, Any], rep: _Report) -> tuple[list[RevisionItem], int, int, int]:
    r0 = {str(f["topic"]).strip().lower(): f for f in rev0.get("findings", [])}
    r1 = {str(f["topic"]).strip().lower(): f for f in rev1.get("findings", [])}
    changes: list[RevisionItem] = []
    resolved = still = regressed = 0
    for topic in sorted(set(r0) | set(r1)):
        f0, f1 = r0.get(topic), r1.get(topic)
        s0 = f0["status"] if f0 else None
        s1 = f1["status"] if f1 else None
        ev1 = [Evidence.model_validate(e) for e in (f1 or {}).get("evidence", [])]
        if s0 == "complies" and s1 is not None and s1 != "complies":
            kind: DriftKind = "regressed"
            regressed += 1
            detail = f"'{topic}' complied in Rev 0 but is '{s1}' in Rev 1."
            rep.flag("revision", topic, f"rev_regression_{topic}", "critical", "complies (as in Rev 0)", s1, detail, ev1)
        elif s0 in FAILING and s1 == "complies":
            kind, detail = "resolved", f"'{topic}' was '{s0}' in Rev 0 and complies in Rev 1."
            resolved += 1
        elif s0 in FAILING and s1 in FAILING:
            kind = "still_failing"
            still += 1
            detail = f"'{topic}' is still '{s1}' (was '{s0}' in Rev 0)."
            rep.flag("revision", topic, f"rev_still_failing_{topic}", "high", "resolved in Rev 1", s1, detail, ev1,
                     status="deviates" if s1 == "deviates" else "unclear")
        elif s0 == "complies" and s1 == "complies":
            kind, detail = "unchanged_pass", f"'{topic}' still complies in Rev 1."
        elif s0 is None and s1 in FAILING:
            kind = "newly_failing"
            detail = f"'{topic}' is new in Rev 1 and is '{s1}'."
            rep.flag("revision", topic, f"rev_new_failure_{topic}", "high", "complies", s1, detail, ev1,
                     status="deviates" if s1 == "deviates" else "unclear")
        elif s1 is None:
            kind = "dropped"
            detail = f"'{topic}' was '{s0}' in Rev 0 but is not checked in Rev 1."
            ev0 = [Evidence.model_validate(e) for e in (f0 or {}).get("evidence", [])]
            rep.flag("revision", topic, f"rev_dropped_{topic}", "medium", f"checked (was '{s0}')", None,
                     detail + " Make sure Rev 1 still covers it.", ev0, status="missing", confidence=0.6)
        else:
            kind, detail = "new_item", f"'{topic}' is new in Rev 1 and is '{s1}'."
        changes.append(RevisionItem(topic=topic, rev0_status=s0, rev1_status=s1, kind=kind, detail=detail))
    return changes, resolved, still, regressed


# ---------- main entry point ----------

def _vendor_from_docs(docs: list[Document]) -> str | None:
    for doc in docs:
        hit = _extract(doc)[0].get("vendor")
        if hit:
            return hit.value
    return None


def run(inp: Input) -> AgentOutput[Result]:
    started = time.perf_counter()
    docs: dict[str, Document] = {}
    rep = _Report()
    checks: list[str] = []

    po_doc = load(inp.po_path, "PO") if inp.po_path else None
    if po_doc:
        docs[po_doc.doc_id] = po_doc

    price_change: float | None = None
    at_stake: float | None = None
    ship_slip: int | None = None
    payment: PaymentAction = "not_applicable"

    if po_doc and inp.acknowledgment_path:
        oa_doc = load(inp.acknowledgment_path, "OA")
        docs[oa_doc.doc_id] = oa_doc
        checks.append("po_vs_acknowledgment")
        price_change, ship_slip = _audit_acknowledgment(po_doc, oa_doc, rep)

    if po_doc and inp.receipt_path and inp.invoice_path:
        rc_doc = load(inp.receipt_path, "RECEIPT")
        inv_doc = load(inp.invoice_path, "INVOICE")
        docs[rc_doc.doc_id] = rc_doc
        docs[inv_doc.doc_id] = inv_doc
        checks.append("three_way_invoice")
        payment, at_stake = _audit_three_way_invoice(po_doc, rc_doc, inv_doc, inp.paid_invoice_ids, rep)

    rev0 = inp.rev0_spec_output or (json.loads(Path(inp.rev0_spec_path).read_text(encoding="utf-8")) if inp.rev0_spec_path else None)
    rev1 = inp.rev1_spec_output or (json.loads(Path(inp.rev1_spec_path).read_text(encoding="utf-8")) if inp.rev1_spec_path else None)
    rev_changes: list[RevisionItem] = []
    resolved = still = regressed = 0
    if rev0 is not None and rev1 is not None:
        checks.append("revision_diff")
        rev_changes, resolved, still, regressed = _audit_revision_drift(rev0, rev1, rep)

    if not checks:
        raise ValueError("Provide at least one check: (po_path + acknowledgment_path), "
                         "(po_path + receipt_path + invoice_path), or (rev0 + rev1 spec outputs).")

    findings, discrepancies = rep.findings, rep.discrepancies
    for idx, f in enumerate(findings, start=1):
        f.finding_id = f"PA-{idx:03d}"
    doc_findings = [f for f in findings if f.evidence and all(ev.doc_id in docs for ev in f.evidence)]
    if doc_findings:
        verify(doc_findings, docs)

    if any(d.severity == "critical" for d in discrepancies) or payment == "dispute":
        verdict: OverallVerdict = "dispute"
    elif discrepancies or any(f.needs_human for f in findings) or payment == "hold_payment":
        verdict = "hold_for_review"
    else:
        verdict = "approved"

    vendor = inp.vendor_id or _vendor_from_docs(list(docs.values())) or "the supplier"
    variance = at_stake if at_stake is not None else (price_change or 0.0)
    if verdict == "approved":
        summary = f"Approved: {vendor}'s documents match the PO on every term checked ({', '.join(checks)})."
    else:
        bits = [f"{len(discrepancies)} issue(s)"]
        if price_change:
            bits.append(f"OA price change {_signed(price_change)}")
        if at_stake:
            bits.append(f"${at_stake:,.2f} of the invoice in question")
        if ship_slip:
            bits.append(f"ship date {ship_slip:+d} days")
        if regressed:
            bits.append(f"{regressed} regression(s)")
        summary = f"{verdict.replace('_', ' ').capitalize()} for {vendor}: " + ", ".join(bits) + "."

    result = Result(
        vendor_id=vendor, verdict=verdict, payment_action=payment, checks_run=checks,
        dollar_variance_usd=round(variance, 2), oa_price_change_usd=price_change, invoice_amount_in_question_usd=at_stake,
        ship_slip_days=ship_slip, discrepancies=discrepancies, revision_changes=rev_changes,
        resolved_count=resolved, still_failing_count=still, regressed_count=regressed, summary=summary,
    )
    return build_output("post_award_auditor", inp.project_id, inp.item_id or "unspecified item", findings, result, started)


if __name__ == "__main__":
    output = run(Input.model_validate_json(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print(output.model_dump_json(indent=2))
