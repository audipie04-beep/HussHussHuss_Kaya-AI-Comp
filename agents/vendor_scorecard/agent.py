"""Vendor trust scorecard / past-performance checker (Expert 9). Written by Kasak; reviewed and extended by the team.

Scores each supplier from the buyer's own past purchase orders (a CSV export). No AI model, so it
costs $0; every number cites the CSV rows it came from, and every row is checked against the file.
  - On-time delivery rate (%), counting open orders already past their promised date as late (needs `as_of`)
  - Average & worst days late
  - Average price creep (%) and total extra billed ($), leaving out changes the buyer approved
    (optional `approved_changes_usd` column; without it, creep is an upper bound)
  - Quality / spec-issue rate (%)
  - Transparent 0-100 Trust Score & tier: trusted | caution | high_risk | insufficient_history

Cross-checks against Bid Leveler's recommended vendor so Amber warns the buyer when
the cheapest bid comes from a historically late or price-creeping supplier.

Run: python -m agents.vendor_scorecard.agent path/to/input.json
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from shared.documents import load
from shared.proof import verify
from shared.schemas import AgentOutput, Evidence, Finding, build_output

CONFIG = {
    # Deliveries within this many days of promised_date still count as on-time.
    "on_time_grace_days": 7,
    # Minimum completed orders required before assigning trusted/caution/high_risk.
    "min_orders_for_rating": 2,
    # Trust score cutoffs (0-100 scale).
    "trusted_min_score": 80.0,
    "caution_min_score": 60.0,
    # Penalty caps for transparent scoring.
    "max_lateness_penalty": 45.0,
    "max_price_creep_penalty": 35.0,
    "max_quality_penalty": 20.0,
}

TrustTier = Literal["trusted", "caution", "high_risk", "insufficient_history"]


class Input(BaseModel):
    project_id: str = "alpha"
    item_id: str | None = None  # for the output envelope only
    history_path: str  # the buyer's past purchase orders (see agents/vendor_scorecard/README.md)
    as_of: str | None = None  # YYYY-MM-DD; open orders past their promised date by then count as late
    vendor_ids: list[str] = Field(default_factory=list)  # Optional filter; empty = score all vendors in CSV
    recommended_vendor_id: str | None = None  # Optional cross-check from Bid Leveler
    bid_leveler_output: dict[str, Any] | None = None
    bid_leveler_output_path: str | None = None


class VendorScore(BaseModel):
    vendor_id: str
    completed_orders: int
    open_overdue_orders: int = 0  # not yet delivered and already past the promised date (as of `as_of`)
    late_orders: int
    on_time_rate_pct: float | None = None
    avg_days_late: float | None = None
    worst_days_late: int | None = None
    avg_price_creep_pct: float | None = None
    total_price_creep_usd: float = 0.0
    spec_issue_orders: int = 0
    trust_score: float | None = None  # 0 to 100
    tier: TrustTier
    po_ids: list[str] = Field(default_factory=list)
    warning: str | None = None


class Result(BaseModel):
    history_path: str
    vendors: list[VendorScore] = Field(default_factory=list)  # Highest trust score first
    recommended_vendor_id: str | None = None
    recommended_vendor_tier: TrustTier | None = None
    cross_check_warning: str | None = None
    summary: str = ""


def _parse_iso_date(raw: str | None) -> tuple[date | None, bool]:
    """Return (date, is_bad_format). Never guesses DD-MM-YYYY vs MM-DD-YYYY."""
    text = (raw or "").strip()
    if not text:
        return None, False
    try:
        return date.fromisoformat(text), False
    except ValueError:
        return None, True


def _parse_float(raw: str | None) -> float | None:
    text = (raw or "").strip().replace("$", "").replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _compute_trust_score(
    on_time_rate: float,
    avg_days_late: float,
    avg_price_creep_pct: float,
    spec_issue_rate: float,
) -> tuple[float, TrustTier]:
    """Transparent 0-100 score from delivery, price discipline, and quality."""
    late_rate = 1.0 - on_time_rate
    # Lateness penalty combines frequency of late orders and severity of delay.
    lateness_pen = min(
        CONFIG["max_lateness_penalty"],
        late_rate * 30.0 + min(avg_days_late, 60.0) * 0.25,
    )
    # Price creep penalty: 10% average creep hits the full 35-point cap.
    creep_pen = min(
        CONFIG["max_price_creep_penalty"],
        max(0.0, avg_price_creep_pct) * 3.5,
    )
    quality_pen = min(
        CONFIG["max_quality_penalty"],
        spec_issue_rate * CONFIG["max_quality_penalty"],
    )
    score = round(max(0.0, 100.0 - lateness_pen - creep_pen - quality_pen), 1)
    if score >= CONFIG["trusted_min_score"]:
        tier: TrustTier = "trusted"
    elif score >= CONFIG["caution_min_score"]:
        tier = "caution"
    else:
        tier = "high_risk"
    return score, tier


def run(inp: Input) -> AgentOutput[Result]:
    started = time.perf_counter()
    hist_doc = load(inp.history_path, "VENDOR_HISTORY")

    recommended_vendor = inp.recommended_vendor_id
    bid_payload = inp.bid_leveler_output or (
        json.loads(Path(inp.bid_leveler_output_path).read_text(encoding="utf-8"))
        if inp.bid_leveler_output_path
        else None
    )
    if recommended_vendor is None and isinstance(bid_payload, dict):
        recommended_vendor = (bid_payload.get("result") or {}).get("recommended_vendor_id")

    as_of, bad_as_of = _parse_iso_date(inp.as_of)
    if bad_as_of:
        raise ValueError(f"as_of must be YYYY-MM-DD, got {inp.as_of!r}")
    rows_by_vendor: dict[str, list[tuple[int, str, dict[str, str]]]] = defaultdict(list)
    bad_date_findings: list[Finding] = []

    reader = csv.DictReader(hist_doc.pages)
    for row in reader:
        line_num = reader.line_num
        if not any((v or "").strip() for v in row.values()):
            continue
        vid = (row.get("vendor_id") or "").strip()
        if not vid:
            continue
        if inp.vendor_ids and vid not in inp.vendor_ids:
            continue
        line_text = hist_doc.pages[line_num - 1]
        rows_by_vendor[vid].append((line_num, line_text, row))

    target_vendors = sorted(set(rows_by_vendor) | set(inp.vendor_ids))
    scores: list[VendorScore] = []
    findings: list[Finding] = []

    for vid in target_vendors:
        vrows = rows_by_vendor.get(vid, [])
        completed = 0
        open_overdue = 0
        late_count = 0
        late_days_list: list[int] = []
        creep_pcts: list[float] = []
        total_creep_usd = 0.0
        spec_issues = 0
        po_ids: list[str] = []
        evidence: list[Evidence] = []

        for line_num, line_text, row in vrows:
            po_id = (row.get("po_id") or "").strip()
            promised, bad_p = _parse_iso_date(row.get("promised_date"))
            actual, bad_a = _parse_iso_date(row.get("actual_delivery_date"))

            if bad_p or bad_a:
                bad_date_findings.append(
                    Finding(
                        finding_id="",
                        topic=f"vendor_history_date_{vid}_{po_id or line_num}",
                        status="unclear",
                        expected="YYYY-MM-DD date",
                        found=f"promised={row.get('promised_date')}, actual={row.get('actual_delivery_date')}",
                        explanation=(
                            f"Row {line_num} for {vid} ({po_id}) has a non-ISO date; "
                            "never guessing DD-MM-YYYY vs MM-DD-YYYY — escalated to human."
                        ),
                        confidence=0.4,
                        needs_human=True,
                        evidence=[
                            Evidence(
                                doc_id=hist_doc.doc_id,
                                file=hist_doc.path.name,
                                page=line_num,
                                quote=line_text,
                            )
                        ],
                    )
                )
                continue

            if promised is None:
                continue
            if actual is None:
                # Still open. Once past its promised date it is late already: count it, with days late so far.
                if as_of is not None and (as_of - promised).days > CONFIG["on_time_grace_days"]:
                    open_overdue += 1
                    late_count += 1
                    late_days_list.append((as_of - promised).days)
                    if po_id:
                        po_ids.append(po_id)
                    evidence.append(Evidence(doc_id=hist_doc.doc_id, file=hist_doc.path.name, page=line_num, quote=line_text))
                continue

            completed += 1
            if po_id:
                po_ids.append(po_id)
            evidence.append(
                Evidence(
                    doc_id=hist_doc.doc_id,
                    file=hist_doc.path.name,
                    page=line_num,
                    quote=line_text,
                )
            )

            days_diff = (actual - promised).days
            if days_diff > CONFIG["on_time_grace_days"]:
                late_count += 1
                late_days_list.append(days_diff)

            po_price = _parse_float(row.get("po_price_usd"))
            inv_price = _parse_float(row.get("final_invoiced_usd"))
            approved = _parse_float(row.get("approved_changes_usd")) or 0.0
            if po_price and po_price > 0 and inv_price is not None:
                delta_usd = round(inv_price - po_price - approved, 2)
                total_creep_usd += delta_usd
                creep_pcts.append((delta_usd / po_price) * 100.0)

            issues_raw = (row.get("spec_issues") or "").strip().lower()
            if issues_raw and issues_raw not in ("0", "none", "no", "false"):
                spec_issues += 1

        rated = completed + open_overdue
        if rated < CONFIG["min_orders_for_rating"]:
            vs = VendorScore(
                vendor_id=vid,
                completed_orders=completed,
                open_overdue_orders=open_overdue,
                late_orders=late_count,
                spec_issue_orders=spec_issues,
                po_ids=po_ids,
                tier="insufficient_history",
                warning=f"Only {completed} completed past order(s) on record (need >= {CONFIG['min_orders_for_rating']}).",
            )
            scores.append(vs)
            findings.append(
                Finding(
                    finding_id="",
                    topic=f"vendor_trust_{vid}",
                    status="missing" if completed == 0 else "unclear",
                    expected=f">= {CONFIG['min_orders_for_rating']} completed past orders",
                    found=None if completed == 0 else f"{completed} completed order(s)",
                    explanation=f"{vid}: insufficient past order history ({completed} order(s)) to rate reliability; verify references manually.",
                    confidence=0.4,
                    needs_human=True,
                    evidence=evidence,
                )
            )
            continue

        on_time_rate = (rated - late_count) / rated
        avg_late = round(sum(late_days_list) / len(late_days_list), 1) if late_days_list else 0.0
        worst_late = max(late_days_list) if late_days_list else 0
        avg_creep = round(sum(creep_pcts) / len(creep_pcts), 2) if creep_pcts else 0.0
        spec_issue_rate = spec_issues / completed if completed else 0.0

        score, tier = _compute_trust_score(on_time_rate, avg_late, avg_creep, spec_issue_rate)
        warning: str | None = None
        if tier != "trusted":
            warning = (
                f"{vid}: {late_count} of {rated} orders late{f' ({open_overdue} still open and overdue)' if open_overdue else ''} "
                f"(avg +{avg_late:g}d, worst +{worst_late}d), avg price creep {avg_creep:+.1f}% "
                f"(${total_creep_usd:+,.0f}), {spec_issues} spec issue(s)."
            )

        vs = VendorScore(
            vendor_id=vid,
            completed_orders=completed,
            open_overdue_orders=open_overdue,
            late_orders=late_count,
            on_time_rate_pct=round(on_time_rate * 100.0, 1),
            avg_days_late=avg_late,
            worst_days_late=worst_late,
            avg_price_creep_pct=avg_creep,
            total_price_creep_usd=round(total_creep_usd, 2),
            spec_issue_orders=spec_issues,
            trust_score=score,
            tier=tier,
            po_ids=po_ids,
            warning=warning,
        )
        scores.append(vs)

        f_status = {"trusted": "complies", "caution": "unclear", "high_risk": "deviates"}[tier]
        findings.append(
            Finding(
                finding_id="",
                topic=f"vendor_trust_{vid}",
                status=f_status,
                expected=f"Trust score >= {CONFIG['trusted_min_score']:g} (trusted)",
                found=f"Score {score}/100 ({tier}): {round(on_time_rate * 100, 1)}% on-time, {avg_creep:+.1f}% price creep",
                explanation=warning or f"{vid} is trusted ({score}/100): {rated - late_count}/{rated} orders on time, {avg_creep:+.1f}% price creep.",
                confidence=0.95 if rated >= 3 else 0.8,
                needs_human=(tier != "trusted"),
                evidence=evidence,
            )
        )

    findings.extend(bad_date_findings)

    # Sort vendors: highest trust score first, insufficient_history last.
    scores.sort(key=lambda v: (v.trust_score is None, -(v.trust_score or 0.0), v.vendor_id))

    # Cross-check against Bid Leveler's recommended vendor.
    rec_tier: TrustTier | None = None
    cross_warn: str | None = None
    if recommended_vendor:
        rec_score = next((s for s in scores if s.vendor_id == recommended_vendor), None)
        if rec_score is None:
            rec_tier = "insufficient_history"
            cross_warn = (f"Recommended vendor {recommended_vendor} has no past orders in {Path(inp.history_path).name}, "
                          "so its reliability is unknown. Check references before awarding.")
        else:
            rec_tier = rec_score.tier
            if rec_score.tier in ("high_risk", "caution", "insufficient_history"):
                cross_warn = (
                    f"Recommended vendor {recommended_vendor} is rated '{rec_score.tier}' "
                    f"(score={rec_score.trust_score}): {rec_score.warning}"
                )

    for idx, f in enumerate(findings, start=1):
        f.finding_id = f"VS-{idx:03d}"

    # Verify all findings that have evidence against the CSV document.
    verify([f for f in findings if f.evidence], {hist_doc.doc_id: hist_doc})

    summary_parts = [
        f"{v.vendor_id}: {v.trust_score}/100 ({v.tier})" if v.trust_score is not None else f"{v.vendor_id}: {v.tier}"
        for v in scores
    ]
    summary = "Vendor trust scores — " + "; ".join(summary_parts) + "."
    if cross_warn:
        summary += f" WARNING: {cross_warn}"

    result = Result(
        history_path=inp.history_path,
        vendors=scores,
        recommended_vendor_id=recommended_vendor,
        recommended_vendor_tier=rec_tier,
        cross_check_warning=cross_warn,
        summary=summary,
    )
    output = build_output("vendor_scorecard", inp.project_id, inp.item_id or "unspecified item", findings, result, started)
    if cross_warn:
        output.needs_human = True
        output.human_reason = cross_warn
    return output


if __name__ == "__main__":
    output = run(Input.model_validate_json(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print(output.model_dump_json(indent=2))
