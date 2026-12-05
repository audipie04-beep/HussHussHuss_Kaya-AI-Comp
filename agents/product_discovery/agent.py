"""Product Discovery / Alternatives Finder (Expert 4).

When a product fails the spec (Expert 1) or arrives too late (Expert 3), searches ONLY
the local catalog of downloaded real datasheets (never the open internet) to find real
equivalent products, verifies every shortlisted candidate through Expert 1 (Spec Compliance),
optionally cross-checks delivery timing, and ranks verified alternatives.

Zero-hallucination design:
- Never searches the open web or invents product/model numbers.
- Copies manufacturer/model strings verbatim from the datasheet with page citations.
- No alternative is recommended unless Expert 1 has verified it (`spec_check_run_id`).
- Escalates to a human (`needs_human = True`) whenever no full match exists in the catalog,
  or a candidate's spec check could not run.
- When searching because the bid is late (reason too_late/both), an alternative is a full match
  only if its lead time is known and it arrives by the need-by date; unknown lead time = partial.

Run: python -m agents.product_discovery.agent path/to/input.json
"""

from __future__ import annotations

import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from agents.spec_compliance.agent import Input as SpecInput
from agents.spec_compliance.agent import run as run_spec_compliance
from shared.documents import Document, load
from shared.proof import verify
from shared.schemas import AgentOutput, Evidence, Finding, build_output

MatchLevel = Literal["full", "partial", "none"]
TimingStatus = Literal["on_time", "at_risk", "late", "unknown"]

KNOWN_MANUFACTURERS = (
    "Siemens",
    "ABB",
    "Eaton",
    "Schneider Electric",
    "Square D",
    "GE",
    "Crestline Power",
    "Meridian Switchgear",
    "Apex Electric",
)


class Input(BaseModel):
    project_id: str = "alpha"
    item_id: str = "SWGR-480V-01"
    reason: Literal["failed_spec", "too_late", "both"] = "failed_spec"
    spec_path: str
    catalog_dir: str = "data/datasheets"
    catalog_paths: list[str] = Field(default_factory=list)  # Explicit PDFs; overrides catalog_dir if set
    exclude_paths: list[str] = Field(default_factory=list)  # e.g., the already-failed vendor datasheet
    max_candidates: int = 3  # Top-N shortlisted datasheets verified through Expert 1
    two_pass: bool = True  # Forwarded to Expert 1
    # Optional delivery timing cross-check (Expert 3 integration):
    order_date: str | None = None  # YYYY-MM-DD
    need_by_date: str | None = None  # YYYY-MM-DD
    # Map of product_id (file stem) -> [min_weeks, max_weeks]
    lead_times_weeks: dict[str, tuple[float, float]] = Field(default_factory=dict)


class AlternativeProduct(BaseModel):
    product_id: str
    file: str
    manufacturer: str
    model: str  # Copied verbatim from the datasheet
    match: MatchLevel
    spec_verdict: Literal["passes", "fails", "needs_review"]
    spec_check_run_id: str
    complies: int
    deviates: int
    missing: int
    unclear: int
    gaps: list[str] = Field(default_factory=list)
    timing_status: TimingStatus = "unknown"
    days_late: int | None = None
    explanation: str
    evidence: list[Evidence] = Field(default_factory=list)


class Result(BaseModel):
    reason: str
    catalog_scanned: int
    candidates_verified: int
    full_matches: int
    partial_matches: int
    no_matches: int
    recommended_product_id: str | None = None
    alternatives: list[AlternativeProduct] = Field(default_factory=list)
    summary: str = ""


def _discover_catalog_files(inp: Input) -> list[Path]:
    excluded = {Path(p).resolve() for p in inp.exclude_paths}
    if inp.catalog_paths:
        raw_paths = [Path(p) for p in inp.catalog_paths]
    else:
        base = Path(inp.catalog_dir)
        raw_paths = sorted(base.rglob("*.pdf")) if base.exists() else []

    files: list[Path] = []
    seen: set[Path] = set()
    for p in raw_paths:
        if not p.exists() or p.suffix.lower() != ".pdf":
            continue
        resolved = p.resolve()
        if resolved in excluded or resolved in seen:
            continue
        seen.add(resolved)
        files.append(p)
    return files


_MODEL = re.compile(r"\bMODEL\s+([A-Z0-9][A-Z0-9\-/\.]+)", re.IGNORECASE)
_TYPE = re.compile(r"(?<!NEMA )\bType\s+[A-Z][A-Z0-9\-]+\b")  # "Type WL", not "NEMA Type 1" or "Type 3R"
_FAMILIES = ("reliagear", "magnum", "power-zone", "wl")


def _find_manufacturer(doc: Document, pages: int = 6) -> tuple[str, Evidence | None]:
    """The known OEM named most often in the first pages, with the line that names it first.

    Real datasheets often keep the brand off page 1 (ABB's ReliaGear bulletin names ABB on
    pages 3 and 6), so page 1 alone is not enough. Short names (ABB, GE) must match case.
    """
    best: tuple[int, int, str, Evidence] | None = None
    for mfr in KNOWN_MANUFACTURERS:
        pattern = re.compile(rf"\b{re.escape(mfr)}\b", 0 if len(mfr) <= 3 else re.IGNORECASE)
        hits = [(i, line.strip()) for i, page in enumerate(doc.pages[:pages])
                for line in page.splitlines() if pattern.search(line)]
        if not hits:
            continue
        page, line = hits[0]
        ev = Evidence(doc_id=doc.doc_id, file=doc.path.name, page=page + 1, quote=line[:160], verified=False)
        if best is None or (len(hits), -page) > (best[0], best[1]):
            best = (len(hits), -page, mfr, ev)
    return (best[2], best[3]) if best else ("Unknown (see datasheet)", None)


def _extract_identity_from_doc(doc: Document) -> tuple[str, str, list[Evidence]]:
    """Manufacturer and model copied verbatim from the datasheet, with the lines that show them.

    Model, in order: a "MODEL X" label, a "Type X" designation, a product family name
    (ReliaGear, Magnum, Power-Zone, WL) as a whole word, then a line that only says
    "switchgear". Nothing found: "Not stated (see datasheet)".
    """
    lines = [line.strip() for line in (doc.pages[0] if doc.pages else "").splitlines() if line.strip()][:25]

    def first(test):
        return next(((line, m) for line in lines if (m := test(line))), None)

    model, model_line = "Not stated (see datasheet)", None
    if hit := first(_MODEL.search):
        model_line, model = hit[0], hit[1].group(1)
    elif hit := first(_TYPE.search):
        model_line, model = hit[0], hit[1].group(0)
    elif hit := first(lambda l: any(re.search(rf"(?<![\w-]){re.escape(k)}(?![\w-])", l.lower()) for k in _FAMILIES)):
        model_line = model = hit[0][:80]
    elif hit := first(lambda l: "switchgear" in l.lower()):
        model_line = model = hit[0][:80]

    manufacturer, mfr_ev = _find_manufacturer(doc)
    evidence = []
    if model_line:
        evidence.append(Evidence(doc_id=doc.doc_id, file=doc.path.name, page=1, quote=model_line[:160], verified=False))
    if mfr_ev and not any(e.quote == mfr_ev.quote for e in evidence):
        evidence.append(mfr_ev)
    return manufacturer, model, evidence


def _shortlist_candidates(
    spec_doc: Document,
    catalog_docs: list[Document],
    max_candidates: int,
) -> list[Document]:
    """Deterministic keyword-overlap shortlist so Expert 1 only runs on likely equivalents."""
    spec_text = "\n".join(spec_doc.pages).lower()
    raw_terms = re.findall(r"[a-z0-9]{3,}", spec_text)
    stop = {"the", "and", "for", "with", "from", "shall", "that", "this", "are", "per", "not", "all", "page"}
    terms = {t for t in raw_terms if t not in stop}

    scored: list[tuple[int, str, Document]] = []
    for doc in catalog_docs:
        low = "\n".join(doc.pages[:8]).lower()
        score = sum(1 for t in terms if t in low)
        scored.append((score, doc.doc_id, doc))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return [doc for _, _, doc in scored[: max(1, max_candidates)]]


def _check_delivery_timing(
    product_id: str,
    order_date_str: str | None,
    need_by_str: str | None,
    lead_times_weeks: dict[str, tuple[float, float]],
) -> tuple[TimingStatus, int | None]:
    """Cross-check candidate arrival window against project need-by date (Expert 3 logic)."""
    if not (order_date_str and need_by_str and product_id in lead_times_weeks):
        return "unknown", None
    try:
        ordered = date.fromisoformat(order_date_str.strip())
        need_by = date.fromisoformat(need_by_str.strip())
    except ValueError:
        return "unknown", None

    low_w, high_w = lead_times_weeks[product_id]
    if low_w < 0 or high_w < 0 or low_w > high_w:
        return "unknown", None

    earliest = ordered + timedelta(weeks=low_w)
    latest = ordered + timedelta(weeks=high_w)
    days_late = (latest - need_by).days
    if earliest > need_by:
        return "late", days_late
    if latest > need_by:
        return "at_risk", days_late
    return "on_time", days_late


def _classify_match(
    spec_verdict: Literal["passes", "fails", "needs_review"],
    deviates: int,
    missing: int,
    unclear: int,
    reason: str,
    timing_status: TimingStatus,
) -> MatchLevel:
    if spec_verdict == "passes":
        # Searching because the bid is late: only an alternative known to arrive on time is a full match.
        if reason in ("too_late", "both") and timing_status != "on_time":
            return "partial"
        return "full"
    if spec_verdict == "needs_review":
        return "partial"
    # Fails spec: only mark partial if it's a single deviation (potentially waivable), else none.
    if deviates == 1 and (missing + unclear) <= 3:
        return "partial"
    return "none"


def run(inp: Input) -> AgentOutput[Result]:
    started = time.perf_counter()
    spec_doc = load(inp.spec_path)
    catalog_files = _discover_catalog_files(inp)
    catalog_docs = [load(p) for p in catalog_files]
    shortlisted = _shortlist_candidates(spec_doc, catalog_docs, inp.max_candidates)

    alternatives: list[AlternativeProduct] = []
    findings: list[Finding] = []
    docs_by_id: dict[str, Document] = {spec_doc.doc_id: spec_doc}
    total_cost = 0.0
    models_used: set[str] = set()

    errors: list[str] = []
    for doc in shortlisted:
        docs_by_id[doc.doc_id] = doc
        manufacturer, model, id_evs = _extract_identity_from_doc(doc)

        # Mandatory verification loop: every candidate is verified through Expert 1 (Spec Compliance).
        # A candidate whose check fails is reported, never recommended, and the others still run.
        try:
            spec_out = run_spec_compliance(
                SpecInput(
                    project_id=inp.project_id,
                    item_id=inp.item_id,
                    vendor_id=doc.doc_id,
                    spec_path=inp.spec_path,
                    product_paths=[str(doc.path)],
                    two_pass=inp.two_pass,
                )
            )
        except Exception as exc:  # model quota, bad PDF, network
            errors.append(f"{doc.path.name}: {type(exc).__name__}: {str(exc)[:160]}")
            continue
        total_cost += spec_out.cost_usd
        if spec_out.model:
            models_used.add(spec_out.model)

        sr = spec_out.result
        timing_status, days_late = _check_delivery_timing(
            doc.doc_id, inp.order_date, inp.need_by_date, inp.lead_times_weeks
        )
        match = _classify_match(
            sr.verdict, sr.deviates, sr.missing, sr.unclear, inp.reason, timing_status
        )

        gap_labels = [
            f"{f.topic} ({f.status})"
            for f in spec_out.findings
            if f.status in ("deviates", "missing", "unclear")
        ]
        if timing_status == "late" and days_late is not None:
            gap_labels.append(f"delivery_timing (late by {days_late}d)")
        elif timing_status == "at_risk" and days_late is not None:
            gap_labels.append(f"delivery_timing (up to {days_late}d late)")
        elif timing_status == "unknown" and inp.reason in ("too_late", "both"):
            gap_labels.append("delivery_timing (lead time unknown)")

        explanation = (
            f"{manufacturer} ({model}) verified via Expert 1 ({spec_out.run_id}): "
            f"verdict={sr.verdict} ({sr.complies} complies, {sr.deviates} deviates, "
            f"{sr.missing} missing, {sr.unclear} unclear), timing={timing_status}."
        )

        # Combine identity evidence + up to 2 verified spec-check evidence quotes.
        ev_list = list(id_evs)
        for f in spec_out.findings:
            if len(ev_list) >= len(id_evs) + 2:
                break
            ev = next((e for e in f.evidence if e.verified and e.doc_id == doc.doc_id), None)
            if ev:
                ev_list.append(ev)

        alternatives.append(
            AlternativeProduct(
                product_id=doc.doc_id,
                file=doc.path.name,
                manufacturer=manufacturer,
                model=model,
                match=match,
                spec_verdict=sr.verdict,
                spec_check_run_id=spec_out.run_id,
                complies=sr.complies,
                deviates=sr.deviates,
                missing=sr.missing,
                unclear=sr.unclear,
                gaps=gap_labels,
                timing_status=timing_status,
                days_late=days_late,
                explanation=explanation,
                evidence=ev_list,
            )
        )

        finding_status = {"full": "complies", "partial": "unclear", "none": "deviates"}[match]
        findings.append(
            Finding(
                finding_id=f"F-{len(findings) + 1:03d}",
                topic=f"alternative_{doc.doc_id}",
                status=finding_status,
                expected=f"Verified catalog equivalent for {inp.item_id} (reason: {inp.reason})",
                found=f"{manufacturer} — {model} ({match} match, {sr.verdict})",
                explanation=explanation,
                confidence=spec_out.overall_confidence if match == "full" else min(spec_out.overall_confidence, 0.65),
                needs_human=(match != "full"),
                evidence=ev_list,
            )
        )

    match_rank = {"full": 0, "partial": 1, "none": 2}
    alternatives.sort(key=lambda a: (match_rank[a.match], a.deviates, a.missing + a.unclear, a.product_id))

    full_n = sum(a.match == "full" for a in alternatives)
    partial_n = sum(a.match == "partial" for a in alternatives)
    none_n = sum(a.match == "none" for a in alternatives)
    recommended = alternatives[0].product_id if alternatives and alternatives[0].match == "full" else None

    checked = len(alternatives)
    if not catalog_files:
        summary = f"No catalog datasheets found in {inp.catalog_dir}; manual sourcing required."
    elif recommended:
        best = alternatives[0]
        summary = (
            f"Found {full_n} verified full match(es) out of {checked} catalog candidate(s). "
            f"Recommended: {best.manufacturer} {best.model} ({best.product_id}, run {best.spec_check_run_id})."
        )
    else:
        summary = (
            f"No full match found in catalog ({partial_n} partial, {none_n} no-match out of {checked} verified). "
            "Human review required to evaluate partial matches or source additional datasheets."
        )

    if errors:
        summary += f" {len(errors)} candidate(s) could not be checked: " + "; ".join(errors)

    findings = verify(findings, docs_by_id)
    result = Result(
        reason=inp.reason,
        catalog_scanned=len(catalog_files),
        candidates_verified=checked,
        full_matches=full_n,
        partial_matches=partial_n,
        no_matches=none_n,
        recommended_product_id=recommended,
        alternatives=alternatives,
        summary=summary,
    )

    output = build_output("product_discovery", inp.project_id, inp.item_id, findings, result, started)
    output.cost_usd = round(total_cost, 4)
    output.model = "+".join(sorted(models_used)) if models_used else None
    if recommended is None or errors:
        output.needs_human = True
        output.human_reason = "; ".join(
            ([] if recommended else ["No full verified match found in local catalog"])
            + ([f"{len(errors)} candidate(s) could not be checked"] if errors else []))
    return output


if __name__ == "__main__":
    output = run(Input.model_validate_json(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print(output.model_dump_json(indent=2))
