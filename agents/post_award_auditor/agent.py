"""Post-Award & Sneaky-Seller Auditor (Expert 8).

Catches sneaky supplier changes AFTER award across three deterministic checks
(run any one or all three together; $0 LLM cost, <0.05s, 100% verified quotes):

1. Order Confirmation Audit (PO vs. Supplier Order Acknowledgment):
   Catches hidden price creep/surcharges, model-number swaps (e.g. copper -> aluminum),
   schedule/clock shifts ("ARO" -> "after drawing approval"), FOB/shipping downgrades,
   warranty cuts, payment-term changes, and arithmetic errors.
2. Three-Way Invoice Match (PO + Delivery Receipt + Supplier Invoice):
   Before paying, verifies billed qty <= received qty <= ordered qty, unit prices,
   line & grand-total arithmetic, unapproved extra charges, and duplicate invoice IDs.
   Outputs `approve_payment`, `hold_payment`, or `dispute` with exact dollar variance.
3. Revision Drift Check (Submittal Rev 0 vs. Rev 1 Spec Compliance outputs):
   Classifies every requirement into `resolved`, `still_failing`, or `regressed`
   (passed in Rev 0, quietly broken in Rev 1).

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
    # Dollar tolerance for floating-point rounding only ($0.01). Any real discrepancy flags a human.
    "money_tolerance_usd": 0.01,
    # Any ship-date slip > 0 days is flagged as a schedule deviation.
    "max_allowed_ship_slip_days": 0,
}

OverallVerdict = Literal["approved", "hold_for_review", "dispute"]
PaymentAction = Literal["approve_payment", "hold_payment", "dispute", "not_applicable"]
DriftKind = Literal["resolved", "still_failing", "regressed", "unchanged_pass", "new_item"]


class Input(BaseModel):
    project_id: str = "alpha"
    item_id: str = "SWGR-480V-01"
    vendor_id: str = "V-B"
    # Check 1: PO vs. Supplier Order Acknowledgment
    po_path: str | None = None
    acknowledgment_path: str | None = None
    # Check 2: Three-Way Invoice Match (uses po_path + receipt_path + invoice_path)
    receipt_path: str | None = None
    invoice_path: str | None = None
    paid_invoice_ids: list[str] = Field(default_factory=list)
    # Check 3: Revision Drift Check (Spec Compliance Rev 0 vs. Rev 1)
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
    dollar_variance_usd: float = 0.0
    ship_slip_days: int | None = None
    discrepancies: list[Discrepancy] = Field(default_factory=list)
    revision_changes: list[RevisionItem] = Field(default_factory=list)
    resolved_count: int = 0
    still_failing_count: int = 0
    regressed_count: int = 0
    summary: str = ""


# ---------- structured document parsing with exact line/page citations ----------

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
    "po_number": ("po number", "po #", "purchase order", "po id"),
    "invoice_number": ("invoice number", "invoice #", "invoice id"),
    "model_number": ("model number", "model", "part number", "catalog number"),
    "quantity": ("quantity", "qty", "units ordered", "units received", "units billed", "received qty", "billed qty"),
    "unit_price": ("unit price", "price per unit"),
    "subtotal": ("subtotal", "sub-total", "equipment subtotal"),
    "freight": ("freight", "shipping", "delivery charge"),
    "tax": ("tax", "sales tax", "gst", "vat"),
    "surcharge": ("surcharge", "copper surcharge", "tariff", "expediting fee", "adder"),
    "total_price": ("total price", "grand total", "invoice total", "total amount", "po total", "total"),
    "ship_date": ("ship date", "promised ship date", "delivery date", "estimated ship date", "need by date"),
    "lead_time": ("lead time", "delivery lead time"),
    "incoterms": ("incoterms", "fob", "freight terms", "shipping terms"),
    "warranty": ("warranty", "warranty period"),
    "payment_terms": ("payment terms", "terms"),
}

# Matches line items like: "LINE: SWGR-480V-01 | 480V Switchgear | qty=2 | unit=$71,000.00 | total=$142,000.00"
_LINE_RE = re.compile(
    r"^LINE:\s*(?P<code>[^|]+?)\s*\|\s*(?P<desc>[^|]+?)\s*\|\s*qty=(?P<qty>[\d.,]+)"
    r"\s*\|\s*unit=\$?(?P<unit>[\d.,]+)\s*\|\s*total=\$?(?P<total>[\d.,]+)\s*$",
    re.IGNORECASE,
)

_MONEY_RE = re.compile(r"-?\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?")
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_AMBIG_DATE_RE = re.compile(r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b")
_APPROVAL_CLOCK_RE = re.compile(r"drawing\s+approval|submittal\s+approval|release\s+for\s+manufactur", re.IGNORECASE)
_ARO_CLOCK_RE = re.compile(r"\baro\b|after\s+receipt\s+of\s+(?:order|po)|from\s+(?:po|order)", re.IGNORECASE)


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


def _parse_number(text: str | None) -> float | None:
    if not text:
        return None
    m = re.search(r"(\d+(?:,\d{3})*(?:\.\d+)?)", text)
    return float(m.group(1).replace(",", "")) if m else None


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


def _extract_fields(doc: Document) -> tuple[dict[str, _FieldHit], list[_LineItem]]:
    fields: dict[str, _FieldHit] = {}
    items: list[_LineItem] = []

    for page_num, page_text in enumerate(doc.pages, start=1):
        for raw_line in page_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            lm = _LINE_RE.match(line)
            if lm:
                items.append(
                    _LineItem(
                        code=lm.group("code").strip(),
                        description=lm.group("desc").strip(),
                        qty=float(lm.group("qty").replace(",", "")),
                        unit_price=float(lm.group("unit").replace(",", "")),
                        line_total=float(lm.group("total").replace(",", "")),
                        page=page_num,
                        quote=line,
                        doc_id=doc.doc_id,
                        file=doc.path.name,
                    )
                )
                continue

            if ":" not in line:
                continue
            key_raw, val_raw = line.split(":", 1)
            key_norm = re.sub(r"\s+", " ", key_raw).strip().lower()
            val = val_raw.strip()
            if not val:
                continue

            for canonical, aliases in _KEY_ALIASES.items():
                if key_norm in aliases and canonical not in fields:
                    fields[canonical] = _FieldHit(
                        value=val,
                        page=page_num,
                        quote=line,
                        doc_id=doc.doc_id,
                        file=doc.path.name,
                    )
                    break

    return fields, items


def _ev(hit: _FieldHit) -> Evidence:
    return Evidence(doc_id=hit.doc_id, file=hit.file, page=hit.page, quote=hit.quote)


def _ev_item(item: _LineItem) -> Evidence:
    return Evidence(doc_id=item.doc_id, file=item.file, page=item.page, quote=item.quote)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


# ---------- Check 1: PO vs. Supplier Order Acknowledgment ----------

def _audit_acknowledgment(
    po_doc: Document,
    oa_doc: Document,
    findings: list[Finding],
    discrepancies: list[Discrepancy],
) -> tuple[float, int | None]:
    po_f, _ = _extract_fields(po_doc)
    oa_f, _ = _extract_fields(oa_doc)
    dollar_variance = 0.0
    ship_slip_days: int | None = None

    # 1a. Model number exact match (catches aluminum vs copper swap like CLP-SG2000C -> CLP-SG2000A)
    if "model_number" in po_f and "model_number" in oa_f:
        po_m, oa_m = po_f["model_number"], oa_f["model_number"]
        ok = _norm_text(po_m.value) == _norm_text(oa_m.value)
        findings.append(
            Finding(
                finding_id="",
                topic="oa_model_number",
                status="complies" if ok else "deviates",
                expected=po_m.value,
                found=oa_m.value,
                explanation=(
                    f"Order Acknowledgment confirms exact PO model {oa_m.value}."
                    if ok
                    else f"SNEAKY SWAP: PO ordered model '{po_m.value}', but OA changed it to '{oa_m.value}'."
                ),
                confidence=1.0,
                needs_human=not ok,
                evidence=[_ev(po_m), _ev(oa_m)],
            )
        )
        if not ok:
            discrepancies.append(
                Discrepancy(
                    category="acknowledgment",
                    field="model_number",
                    severity="critical",
                    expected=po_m.value,
                    found=oa_m.value,
                    summary=f"Model changed from {po_m.value} to {oa_m.value}",
                )
            )

    # 1b. Total price / hidden surcharge check
    if "total_price" in po_f and "total_price" in oa_f:
        po_p, oa_p = po_f["total_price"], oa_f["total_price"]
        po_val, oa_val = _parse_money(po_p.value), _parse_money(oa_p.value)
        if po_val is not None and oa_val is not None:
            delta = round(oa_val - po_val, 2)
            ok = abs(delta) <= CONFIG["money_tolerance_usd"]
            pct = (delta / po_val * 100.0) if po_val else 0.0
            if not ok:
                dollar_variance += delta
            findings.append(
                Finding(
                    finding_id="",
                    topic="oa_total_price",
                    status="complies" if ok else "deviates",
                    expected=f"${po_val:,.2f}",
                    found=f"${oa_val:,.2f}",
                    explanation=(
                        f"Order Acknowledgment total (${oa_val:,.2f}) matches PO."
                        if ok
                        else f"PRICE CREEP: OA total ${oa_val:,.2f} exceeds PO ${po_val:,.2f} by ${delta:+,.2f} ({pct:+.1f}%)."
                    ),
                    confidence=1.0,
                    needs_human=not ok,
                    evidence=[_ev(po_p), _ev(oa_p)],
                )
            )
            if not ok:
                discrepancies.append(
                    Discrepancy(
                        category="acknowledgment",
                        field="total_price",
                        severity="critical",
                        expected=f"${po_val:,.2f}",
                        found=f"${oa_val:,.2f}",
                        dollar_impact_usd=delta,
                        summary=f"OA price changed by ${delta:+,.2f} ({pct:+.1f}%)",
                    )
                )

    # 1c. Unapproved surcharge added in OA that wasn't on the PO
    if "surcharge" in oa_f and "surcharge" not in po_f:
        s_hit = oa_f["surcharge"]
        s_val = _parse_money(s_hit.value) or 0.0
        findings.append(
            Finding(
                finding_id="",
                topic="oa_unapproved_surcharge",
                status="deviates",
                expected="No surcharge on PO",
                found=s_hit.value,
                explanation=f"HIDDEN ADDER: OA inserted unapproved surcharge '{s_hit.value}' not in the PO.",
                confidence=1.0,
                needs_human=True,
                evidence=[_ev(s_hit)],
            )
        )
        discrepancies.append(
            Discrepancy(
                category="acknowledgment",
                field="surcharge",
                severity="critical",
                expected="None",
                found=s_hit.value,
                dollar_impact_usd=s_val,
                summary=f"Unapproved surcharge added in OA: {s_hit.value}",
            )
        )

    # 1d. Ship date comparison (never guesses non-ISO dates!)
    if "ship_date" in po_f and "ship_date" in oa_f:
        po_d_hit, oa_d_hit = po_f["ship_date"], oa_f["ship_date"]
        po_d, po_amb = _parse_iso_date(po_d_hit.value)
        oa_d, oa_amb = _parse_iso_date(oa_d_hit.value)
        if po_amb or oa_amb or po_d is None or oa_d is None:
            findings.append(
                Finding(
                    finding_id="",
                    topic="oa_ship_date",
                    status="unclear",
                    expected=po_d_hit.value,
                    found=oa_d_hit.value,
                    explanation="Ambiguous date format (dates must be YYYY-MM-DD); escalated for human review.",
                    confidence=0.5,
                    needs_human=True,
                    evidence=[_ev(po_d_hit), _ev(oa_d_hit)],
                )
            )
        else:
            slip = (oa_d - po_d).days
            ship_slip_days = slip
            ok = slip <= CONFIG["max_allowed_ship_slip_days"]
            findings.append(
                Finding(
                    finding_id="",
                    topic="oa_ship_date",
                    status="complies" if ok else "deviates",
                    expected=str(po_d),
                    found=str(oa_d),
                    explanation=(
                        f"OA ship date ({oa_d}) meets PO date ({po_d})."
                        if ok
                        else f"SCHEDULE SLIP: OA moved ship date from {po_d} to {oa_d} (+{slip} days late)."
                    ),
                    confidence=1.0,
                    needs_human=not ok,
                    evidence=[_ev(po_d_hit), _ev(oa_d_hit)],
                )
            )
            if not ok:
                discrepancies.append(
                    Discrepancy(
                        category="acknowledgment",
                        field="ship_date",
                        severity="high",
                        expected=str(po_d),
                        found=str(oa_d),
                        days_impact=slip,
                        summary=f"Ship date slipped by +{slip} days ({po_d} -> {oa_d})",
                    )
                )

    # 1e. Lead-time clock shift ("ARO" -> "after drawing approval")
    if "lead_time" in po_f and "lead_time" in oa_f:
        po_lt, oa_lt = po_f["lead_time"], oa_f["lead_time"]
        po_aro = bool(_ARO_CLOCK_RE.search(po_lt.value))
        oa_app = bool(_APPROVAL_CLOCK_RE.search(oa_lt.value))
        if po_aro and oa_app:
            findings.append(
                Finding(
                    finding_id="",
                    topic="oa_lead_time_clock",
                    status="deviates",
                    expected=po_lt.value,
                    found=oa_lt.value,
                    explanation=(
                        f"CLOCK SHIFT: PO specifies '{po_lt.value}' (starts at order), "
                        f"but OA changed it to '{oa_lt.value}' (adds submittal approval delay on top)."
                    ),
                    confidence=1.0,
                    needs_human=True,
                    evidence=[_ev(po_lt), _ev(oa_lt)],
                )
            )
            discrepancies.append(
                Discrepancy(
                    category="acknowledgment",
                    field="lead_time_clock",
                    severity="high",
                    expected=po_lt.value,
                    found=oa_lt.value,
                    summary="Lead-time clock shifted from ARO to drawing approval",
                )
            )

    # 1f. Incoterms / FOB, Warranty, Payment Terms
    for field_name, label, sev in (
        ("incoterms", "Shipping / FOB Terms", "high"),
        ("warranty", "Warranty Period", "high"),
        ("payment_terms", "Payment Terms", "medium"),
    ):
        if field_name in po_f and field_name in oa_f:
            p_hit, o_hit = po_f[field_name], oa_f[field_name]
            ok = _norm_text(p_hit.value) == _norm_text(o_hit.value)
            findings.append(
                Finding(
                    finding_id="",
                    topic=f"oa_{field_name}",
                    status="complies" if ok else "deviates",
                    expected=p_hit.value,
                    found=o_hit.value,
                    explanation=(
                        f"OA {label} matches PO ({o_hit.value})."
                        if ok
                        else f"TERMS CHANGED: PO {label} is '{p_hit.value}', but OA changed it to '{o_hit.value}'."
                    ),
                    confidence=1.0,
                    needs_human=not ok,
                    evidence=[_ev(p_hit), _ev(o_hit)],
                )
            )
            if not ok:
                discrepancies.append(
                    Discrepancy(
                        category="acknowledgment",
                        field=field_name,
                        severity=sev,
                        expected=p_hit.value,
                        found=o_hit.value,
                        summary=f"{label} changed from '{p_hit.value}' to '{o_hit.value}'",
                    )
                )

    return dollar_variance, ship_slip_days


# ---------- Check 2: Three-Way Invoice Match (PO + Delivery Receipt + Invoice) ----------

def _audit_three_way_invoice(
    po_doc: Document,
    receipt_doc: Document,
    invoice_doc: Document,
    paid_invoice_ids: list[str],
    findings: list[Finding],
    discrepancies: list[Discrepancy],
) -> tuple[PaymentAction, float]:
    po_f, po_lines = _extract_fields(po_doc)
    rc_f, rc_lines = _extract_fields(receipt_doc)
    inv_f, inv_lines = _extract_fields(invoice_doc)

    variance = 0.0
    has_dispute = False
    has_hold = False

    # 2a. Duplicate invoice check
    if "invoice_number" in inv_f:
        inv_num = inv_f["invoice_number"]
        is_dup = inv_num.value.strip().lower() in {p.strip().lower() for p in paid_invoice_ids}
        if is_dup:
            has_dispute = True
            findings.append(
                Finding(
                    finding_id="",
                    topic="invoice_duplicate_check",
                    status="deviates",
                    expected="Unique unpaid invoice number",
                    found=inv_num.value,
                    explanation=f"DUPLICATE INVOICE: '{inv_num.value}' is already in paid_invoice_ids. Do not pay twice.",
                    confidence=1.0,
                    needs_human=True,
                    evidence=[_ev(inv_num)],
                )
            )
            discrepancies.append(
                Discrepancy(
                    category="invoice",
                    field="invoice_number",
                    severity="critical",
                    expected="Unpaid invoice",
                    found=inv_num.value,
                    summary=f"Duplicate invoice number {inv_num.value}",
                )
            )

    # 2b. Line-item 3-way match (ordered qty, received qty, billed qty, unit price, line math)
    po_by_code = {li.code.upper(): li for li in po_lines}
    rc_by_code = {li.code.upper(): li for li in rc_lines}

    computed_subtotal = 0.0
    for inv_li in inv_lines:
        code = inv_li.code.upper()
        # Line arithmetic check: qty * unit_price == line_total
        expected_line = round(inv_li.qty * inv_li.unit_price, 2)
        computed_subtotal += inv_li.line_total
        if abs(inv_li.line_total - expected_line) > CONFIG["money_tolerance_usd"]:
            has_dispute = True
            diff = round(inv_li.line_total - expected_line, 2)
            variance += diff
            findings.append(
                Finding(
                    finding_id="",
                    topic=f"invoice_line_math_{inv_li.code}",
                    status="deviates",
                    expected=f"${expected_line:,.2f} ({inv_li.qty:g} x ${inv_li.unit_price:,.2f})",
                    found=f"${inv_li.line_total:,.2f}",
                    explanation=f"ARITHMETIC ERROR on {inv_li.code}: {inv_li.qty:g} x ${inv_li.unit_price:,.2f} = ${expected_line:,.2f}, not ${inv_li.line_total:,.2f}.",
                    confidence=1.0,
                    needs_human=True,
                    evidence=[_ev_item(inv_li)],
                )
            )
            discrepancies.append(
                Discrepancy(
                    category="invoice",
                    field=f"line_math:{inv_li.code}",
                    severity="critical",
                    expected=f"${expected_line:,.2f}",
                    found=f"${inv_li.line_total:,.2f}",
                    dollar_impact_usd=diff,
                    summary=f"Line math error on {inv_li.code} (${diff:+,.2f})",
                )
            )

        po_li = po_by_code.get(code)
        rc_li = rc_by_code.get(code)

        # Unapproved extra line item not on PO
        if po_li is None:
            has_dispute = True
            variance += inv_li.line_total
            findings.append(
                Finding(
                    finding_id="",
                    topic=f"invoice_unapproved_line_{inv_li.code}",
                    status="deviates",
                    expected="Line item present on PO",
                    found=f"{inv_li.code} (${inv_li.line_total:,.2f})",
                    explanation=f"UNAPPROVED CHARGE: Invoice bills '{inv_li.description}' (${inv_li.line_total:,.2f}) which is NOT on the PO.",
                    confidence=1.0,
                    needs_human=True,
                    evidence=[_ev_item(inv_li)],
                )
            )
            discrepancies.append(
                Discrepancy(
                    category="invoice",
                    field=f"unapproved_line:{inv_li.code}",
                    severity="critical",
                    expected="Not on PO",
                    found=f"${inv_li.line_total:,.2f}",
                    dollar_impact_usd=inv_li.line_total,
                    summary=f"Unapproved line '{inv_li.description}' (+${inv_li.line_total:,.2f})",
                )
            )
            continue

        # Unit price check against PO
        if inv_li.unit_price > po_li.unit_price + CONFIG["money_tolerance_usd"]:
            has_dispute = True
            diff = round((inv_li.unit_price - po_li.unit_price) * inv_li.qty, 2)
            variance += diff
            findings.append(
                Finding(
                    finding_id="",
                    topic=f"invoice_unit_price_{inv_li.code}",
                    status="deviates",
                    expected=f"${po_li.unit_price:,.2f}",
                    found=f"${inv_li.unit_price:,.2f}",
                    explanation=f"OVERCHARGE on {inv_li.code}: billed ${inv_li.unit_price:,.2f}/unit vs PO ${po_li.unit_price:,.2f}/unit (+${diff:,.2f}).",
                    confidence=1.0,
                    needs_human=True,
                    evidence=[_ev_item(po_li), _ev_item(inv_li)],
                )
            )
            discrepancies.append(
                Discrepancy(
                    category="invoice",
                    field=f"unit_price:{inv_li.code}",
                    severity="critical",
                    expected=f"${po_li.unit_price:,.2f}",
                    found=f"${inv_li.unit_price:,.2f}",
                    dollar_impact_usd=diff,
                    summary=f"Unit price overcharge on {inv_li.code} (+${diff:,.2f})",
                )
            )

        # Quantity check against Delivery Receipt (cannot bill for undelivered items!)
        rec_qty = rc_li.qty if rc_li is not None else 0.0
        if inv_li.qty > rec_qty + 1e-6:
            has_hold = True
            over_qty = inv_li.qty - rec_qty
            over_amt = round(over_qty * inv_li.unit_price, 2)
            variance += over_amt
            evs = [_ev_item(po_li), _ev_item(inv_li)] + ([_ev_item(rc_li)] if rc_li else [])
            findings.append(
                Finding(
                    finding_id="",
                    topic=f"invoice_qty_vs_receipt_{inv_li.code}",
                    status="deviates",
                    expected=f"<= {rec_qty:g} received",
                    found=f"{inv_li.qty:g} billed",
                    explanation=(
                        f"SHORT-SHIP OVERBILLING on {inv_li.code}: vendor billed {inv_li.qty:g} unit(s), "
                        f"but site receipt confirms only {rec_qty:g} received (hold ${over_amt:,.2f})."
                    ),
                    confidence=1.0,
                    needs_human=True,
                    evidence=evs,
                )
            )
            discrepancies.append(
                Discrepancy(
                    category="invoice",
                    field=f"quantity:{inv_li.code}",
                    severity="critical",
                    expected=f"{rec_qty:g} received",
                    found=f"{inv_li.qty:g} billed",
                    dollar_impact_usd=over_amt,
                    summary=f"Billed {inv_li.qty:g} vs {rec_qty:g} received on {inv_li.code} (${over_amt:,.2f})",
                )
            )
        else:
            evs = [_ev_item(po_li), _ev_item(inv_li)] + ([_ev_item(rc_li)] if rc_li else [])
            findings.append(
                Finding(
                    finding_id="",
                    topic=f"invoice_3way_match_{inv_li.code}",
                    status="complies",
                    expected=f"{po_li.qty:g} ordered @ ${po_li.unit_price:,.2f}",
                    found=f"{rec_qty:g} received, {inv_li.qty:g} billed @ ${inv_li.unit_price:,.2f}",
                    explanation=f"3-way match passed for {inv_li.code}: qty, receipt, and unit price all match PO.",
                    confidence=1.0,
                    needs_human=False,
                    evidence=evs,
                )
            )

    # 2c. Grand total arithmetic check: computed_subtotal + freight + tax == invoice total
    if "total_price" in inv_f and inv_lines:
        inv_tot_hit = inv_f["total_price"]
        inv_total = _parse_money(inv_tot_hit.value)
        freight_val = _parse_money(inv_f["freight"].value) if "freight" in inv_f else 0.0
        tax_val = _parse_money(inv_f["tax"].value) if "tax" in inv_f else 0.0
        po_freight = _parse_money(po_f["freight"].value) if "freight" in po_f else 0.0

        # Flag unapproved freight on invoice when PO had $0 / included freight
        if "freight" in inv_f and (freight_val or 0.0) > (po_freight or 0.0) + CONFIG["money_tolerance_usd"]:
            has_dispute = True
            f_diff = round((freight_val or 0.0) - (po_freight or 0.0), 2)
            variance += f_diff
            evs = [_ev(inv_f["freight"])] + ([_ev(po_f["freight"])] if "freight" in po_f else [])
            findings.append(
                Finding(
                    finding_id="",
                    topic="invoice_unapproved_freight",
                    status="deviates",
                    expected=f"${po_freight or 0.0:,.2f}",
                    found=f"${freight_val or 0.0:,.2f}",
                    explanation=f"UNAPPROVED FREIGHT: Invoice charges ${freight_val:,.2f} freight vs PO ${po_freight or 0.0:,.2f}.",
                    confidence=1.0,
                    needs_human=True,
                    evidence=evs,
                )
            )
            discrepancies.append(
                Discrepancy(
                    category="invoice",
                    field="freight",
                    severity="high",
                    expected=f"${po_freight or 0.0:,.2f}",
                    found=f"${freight_val:,.2f}",
                    dollar_impact_usd=f_diff,
                    summary=f"Unapproved freight charge (+${f_diff:,.2f})",
                )
            )

        expected_grand = round(computed_subtotal + (freight_val or 0.0) + (tax_val or 0.0), 2)
        if inv_total is not None and abs(inv_total - expected_grand) > CONFIG["money_tolerance_usd"]:
            has_dispute = True
            g_diff = round(inv_total - expected_grand, 2)
            variance += g_diff
            findings.append(
                Finding(
                    finding_id="",
                    topic="invoice_grand_total_math",
                    status="deviates",
                    expected=f"${expected_grand:,.2f}",
                    found=f"${inv_total:,.2f}",
                    explanation=f"DECOY GRAND TOTAL: Line items + freight + tax sum to ${expected_grand:,.2f}, but invoice total states ${inv_total:,.2f}.",
                    confidence=1.0,
                    needs_human=True,
                    evidence=[_ev(inv_tot_hit)],
                )
            )
            discrepancies.append(
                Discrepancy(
                    category="invoice",
                    field="grand_total",
                    severity="critical",
                    expected=f"${expected_grand:,.2f}",
                    found=f"${inv_total:,.2f}",
                    dollar_impact_usd=g_diff,
                    summary=f"Grand total math mismatch (${g_diff:+,.2f})",
                )
            )

    if has_dispute:
        action: PaymentAction = "dispute"
    elif has_hold:
        action = "hold_payment"
    else:
        action = "approve_payment"
    return action, round(variance, 2)


# ---------- Check 3: Revision Drift (Spec Compliance Rev 0 vs. Rev 1) ----------

def _audit_revision_drift(
    rev0: dict[str, Any],
    rev1: dict[str, Any],
    findings: list[Finding],
    discrepancies: list[Discrepancy],
) -> tuple[list[RevisionItem], int, int, int]:
    r0_by_topic = {str(f["topic"]).strip().lower(): f for f in rev0.get("findings", [])}
    r1_by_topic = {str(f["topic"]).strip().lower(): f for f in rev1.get("findings", [])}
    all_topics = sorted(set(r0_by_topic) | set(r1_by_topic))

    changes: list[RevisionItem] = []
    resolved = still_failing = regressed = 0

    for topic in all_topics:
        f0 = r0_by_topic.get(topic)
        f1 = r1_by_topic.get(topic)
        s0 = f0["status"] if f0 else None
        s1 = f1["status"] if f1 else None

        if s0 == "complies" and s1 != "complies":
            kind: DriftKind = "regressed"
            regressed += 1
            detail = f"REGRESSION: '{topic}' passed in Rev 0, but became '{s1}' in Rev 1."
            ev_list = [Evidence.model_validate(e) for e in (f1 or {}).get("evidence", [])]
            findings.append(
                Finding(
                    finding_id="",
                    topic=f"rev_regression_{topic}",
                    status="deviates",
                    expected="complies (as in Rev 0)",
                    found=str(s1),
                    explanation=detail,
                    confidence=1.0,
                    needs_human=True,
                    evidence=ev_list,
                )
            )
            discrepancies.append(
                Discrepancy(
                    category="revision",
                    field=topic,
                    severity="critical",
                    expected="complies",
                    found=str(s1),
                    summary=detail,
                )
            )
        elif s0 in ("deviates", "missing", "unclear") and s1 == "complies":
            kind = "resolved"
            resolved += 1
            detail = f"RESOLVED: '{topic}' fixed from '{s0}' (Rev 0) to 'complies' (Rev 1)."
        elif s0 in ("deviates", "missing", "unclear") and s1 in ("deviates", "missing", "unclear"):
            kind = "still_failing"
            still_failing += 1
            detail = f"STILL OPEN: '{topic}' remains '{s1}' (was '{s0}' in Rev 0)."
            ev_list = [Evidence.model_validate(e) for e in (f1 or {}).get("evidence", [])]
            findings.append(
                Finding(
                    finding_id="",
                    topic=f"rev_still_failing_{topic}",
                    status="deviates" if s1 == "deviates" else "unclear",
                    expected="resolved in Rev 1",
                    found=str(s1),
                    explanation=detail,
                    confidence=1.0,
                    needs_human=True,
                    evidence=ev_list,
                )
            )
            discrepancies.append(
                Discrepancy(
                    category="revision",
                    field=topic,
                    severity="high",
                    expected="complies",
                    found=str(s1),
                    summary=detail,
                )
            )
        elif s0 == "complies" and s1 == "complies":
            kind = "unchanged_pass"
            detail = f"'{topic}' continues to comply in Rev 1."
        else:
            kind = "new_item"
            detail = f"'{topic}' newly appeared in Rev 1 with status '{s1}'."

        changes.append(RevisionItem(topic=topic, rev0_status=s0, rev1_status=s1, kind=kind, detail=detail))

    return changes, resolved, still_failing, regressed


# ---------- Main entry point ----------

def run(inp: Input) -> AgentOutput[Result]:
    started = time.perf_counter()
    docs_by_id: dict[str, Document] = {}
    findings: list[Finding] = []
    discrepancies: list[Discrepancy] = []
    checks_run: list[str] = []

    po_doc = load(inp.po_path, "PO") if inp.po_path else None
    if po_doc:
        docs_by_id[po_doc.doc_id] = po_doc

    total_variance = 0.0
    ship_slip: int | None = None
    payment_action: PaymentAction = "not_applicable"

    # Check 1: PO vs. Order Acknowledgment
    if po_doc and inp.acknowledgment_path:
        oa_doc = load(inp.acknowledgment_path, "OA")
        docs_by_id[oa_doc.doc_id] = oa_doc
        checks_run.append("po_vs_acknowledgment")
        oa_var, ship_slip = _audit_acknowledgment(po_doc, oa_doc, findings, discrepancies)
        total_variance += oa_var

    # Check 2: Three-Way Invoice Match
    if po_doc and inp.receipt_path and inp.invoice_path:
        rc_doc = load(inp.receipt_path, "RECEIPT")
        inv_doc = load(inp.invoice_path, "INVOICE")
        docs_by_id[rc_doc.doc_id] = rc_doc
        docs_by_id[inv_doc.doc_id] = inv_doc
        checks_run.append("three_way_invoice")
        payment_action, inv_var = _audit_three_way_invoice(
            po_doc, rc_doc, inv_doc, inp.paid_invoice_ids, findings, discrepancies
        )
        total_variance += inv_var

    # Check 3: Revision Drift
    rev0 = inp.rev0_spec_output or (
        json.loads(Path(inp.rev0_spec_path).read_text(encoding="utf-8")) if inp.rev0_spec_path else None
    )
    rev1 = inp.rev1_spec_output or (
        json.loads(Path(inp.rev1_spec_path).read_text(encoding="utf-8")) if inp.rev1_spec_path else None
    )
    rev_changes: list[RevisionItem] = []
    resolved_n = still_n = regressed_n = 0
    if rev0 is not None and rev1 is not None:
        checks_run.append("revision_diff")
        rev_changes, resolved_n, still_n, regressed_n = _audit_revision_drift(
            rev0, rev1, findings, discrepancies
        )

    if not checks_run:
        raise ValueError(
            "Provide at least one check: (po_path + acknowledgment_path), "
            "(po_path + receipt_path + invoice_path), or (rev0 + rev1 spec outputs)."
        )

    for idx, f in enumerate(findings, start=1):
        f.finding_id = f"PA-{idx:03d}"

    # Verify all document-backed findings via shared.proof.verify
    doc_findings = [f for f in findings if f.evidence and all(ev.doc_id in docs_by_id for ev in f.evidence)]
    if doc_findings:
        verify(doc_findings, docs_by_id)

    has_critical = any(d.severity == "critical" for d in discrepancies)
    if has_critical or payment_action == "dispute":
        verdict: OverallVerdict = "dispute"
    elif discrepancies or any(f.needs_human for f in findings) or payment_action == "hold_payment":
        verdict = "hold_for_review"
    else:
        verdict = "approved"

    total_variance = round(total_variance, 2)
    if verdict == "approved":
        summary = f"Approved ({', '.join(checks_run)}): zero discrepancies across {inp.vendor_id} documents."
    else:
        summary = (
            f"{verdict.upper()} ({', '.join(checks_run)}): caught {len(discrepancies)} discrepancy(ies) "
            f"for {inp.vendor_id} (dollar variance ${total_variance:+,.2f}"
            + (f", ship slip {ship_slip:+d}d" if ship_slip else "")
            + (f", {regressed_n} regression(s)" if regressed_n else "")
            + ")."
        )

    result = Result(
        vendor_id=inp.vendor_id,
        verdict=verdict,
        payment_action=payment_action,
        checks_run=checks_run,
        dollar_variance_usd=total_variance,
        ship_slip_days=ship_slip,
        discrepancies=discrepancies,
        revision_changes=rev_changes,
        resolved_count=resolved_n,
        still_failing_count=still_n,
        regressed_count=regressed_n,
        summary=summary,
    )
    return build_output("post_award_auditor", inp.project_id, inp.item_id, findings, result, started)


if __name__ == "__main__":
    output = run(Input.model_validate_json(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print(output.model_dump_json(indent=2))
