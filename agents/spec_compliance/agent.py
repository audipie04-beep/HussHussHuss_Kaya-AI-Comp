"""Spec Compliance Checker (owner: Kasak).

Checks a supplier's product documents against the project spec, requirement by requirement.
Produces verified findings, a pass/fail/needs_review verdict, a prioritized "What's missing?"
gap list for Expert 5 (Clarification Drafter), and optional highlighted PDF visual proofs.

Run: python -m agents.spec_compliance.agent path/to/input.json
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from agents.spec_compliance.llm_client import ask_structured, combine_llm_results
from agents.spec_compliance.pdf_tables import extract_page_tables
from agents.spec_compliance.unit_checker import _extract_quantities, check_finding_units
from agents.spec_compliance.visual_proof import VisualProofRef, render_visual_proofs
from shared.documents import Document, load
from shared.proof import _normalize, quote_found, verify
from shared.schemas import AgentOutput, Evidence, Finding, build_output

Priority = Literal["blocking", "important", "minor"]

# Topics that block technical approval if missing or unclear on 480V switchgear.
BLOCKING_TOPICS = {
    "voltage",
    "system_voltage",
    "rated_voltage",
    "bus_rating",
    "main_bus",
    "bus_material",
    "ampacity",
    "current",
    "short_circuit",
    "aic",
    "sccr",
    "interrupting_rating",
    "fault_rating",
    "standards",
    "ul_listing",
    "ansi",
    "enclosure",
    "nema",
    "breaker",
    "main_breaker",
    "trip_unit",
    "warranty",
    "seismic",
}

IMPORTANT_TOPICS = {
    "metering",
    "communications",
    "arc_flash",
    "maintenance_switch",
    "surge_protection",
    "spd",
    "ground_fault",
    "dimensions",
    "footprint",
    "ambient_temperature",
    "finish",
    "paint",
    "testing",
    "factory_test",
    "lead_time",
}

# Phrases in a supplier's quote/value that signal conditional or excluded compliance
# (never allow silent "complies" when the supplier says "optional" or "consult factory").
CONDITIONAL_SUPPLIER_PHRASES = (
    "optional",
    "consult factory",
    "upon request",
    "on request",
    "by others",
    "not included",
    "excluded",
    "extra cost",
    "at additional cost",
    "available separately",
)
# The same idea as whole-word patterns, so common variants are caught too ("available as an option",
# "contact the factory", "price adder", "sold separately", "not standard", "provided if specified").
CONDITIONAL_PATTERNS = [re.compile(p) for p in (
    r"\boptional\b", r"\boptions?\b", r"\b(?:consult|contact)(?: the)? factory\b", r"\b(?:up)?on request\b",
    r"\bby others\b", r"\bnot included\b", r"\bexcluded\b", r"\bextra cost\b", r"\badditional (?:cost|charge)\b",
    r"\b(?:price )?adder\b", r"\b(?:available|sold) separately\b", r"\bnot standard\b", r"\bif specified\b",
)]

# Words too general to link a contradiction to a finding on their own ("bus" fits both bus material
# and bus ampacity).
GENERIC_TOPIC_WORDS = {"main", "bus", "rating", "ratings", "system", "type", "unit", "general", "product"}


def _flat(text: str) -> str:
    """Normalized like shared.proof (case, spacing, quote marks, dashes), without thousands commas."""
    return " ".join(_normalize(text).replace(",", "").split())


def _exact_page(quote: str, doc: Document, cited: int | None) -> int | None:
    """Page where the quote appears exactly (after normalizing), cited page first; None if nowhere."""
    order = sorted(range(1, len(doc.pages) + 1), key=lambda n: n != cited)
    return next((n for n in order if _flat(quote) in _flat(doc.pages[n - 1])), None)


def _verify_strict(findings: list[Finding], docs_by_id: dict[str, Document]) -> list[Finding]:
    """shared.proof.verify, plus: a quote containing a number must be copied exactly.

    verify() accepts quotes that are 90% the same as the page, so "65 kA RMS symmetrical at 480V AC."
    passes against a page that says "42 kA ...", and "5-year ... warranty" against "3-year ...".
    """
    checked = verify(findings, docs_by_id)
    for finding in checked:
        for ev in finding.evidence:
            if ev.verified and re.search(r"\d", ev.quote):
                page = _exact_page(ev.quote, docs_by_id[ev.doc_id], ev.page)
                ev.verified, ev.page = page is not None, page or ev.page
        if any(not ev.verified for ev in finding.evidence):
            finding.confidence = min(finding.confidence, 0.3)
            finding.needs_human = True
    return checked


def _source_lines(ev: Evidence, docs_by_id: dict[str, Document]) -> str:
    """The full lines a verified quote comes from, so a quote can't leave out the "optional" half
    of its line ("Digital meter included; Modbus TCP/IP available via optional module")."""
    doc = docs_by_id.get(ev.doc_id)
    if doc is None or not ev.page or ev.page > len(doc.pages):
        return ev.quote
    q = _normalize(ev.quote)
    lines = [_normalize(line) for line in doc.pages[ev.page - 1].splitlines()]
    hits = [line for line in lines if line and (q in line or (len(line) >= 12 and line in q))]
    return " ".join(hits) or ev.quote


def _fresh_id(used: set[str]) -> str:
    """The lowest F-NNN not used yet (and mark it used). Position-based IDs collided: a finding added
    for a skipped requirement could share an ID with a model finding, and repair then replaced both."""
    n = 1
    while f"F-{n:03d}" in used:
        n += 1
    used.add(f"F-{n:03d}")
    return f"F-{n:03d}"


def _words(text: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", text.lower()) if len(w) >= 2}


def _about_topic(finding: Finding, lines: str, spec_quotes: list[str]) -> bool:
    """Does the supplier line a quote comes from talk about this finding's topic?

    A short quote verifies on any line that contains it: "included on main breaker" came from the
    trip-unit line, and made a missing ERMS look included. A line is on topic if it shares a word
    (first 5 letters) with the topic, or a code with a number (UL 1558, C37.20.1) with the spec quote.
    On the 174 verified findings from our test runs this flagged none that were right.
    """
    stems = lambda ws: {w[:5] for w in ws}
    line_words = _words(lines)
    topic = _words(finding.topic) - {"and", "the", "of", "for", "with"}
    codes = {w for w in _words(" ".join(spec_quotes)) if re.search(r"\d", w)}
    return bool(stems(topic) & stems(line_words)) or bool(codes & line_words)


def _topic_words(topic: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", topic.lower()) if w}


def _topics_match(a: str, b: str) -> bool:
    """Same topic, or one topic's words are all in the other and include a specific word."""
    wa, wb = _topic_words(a), _topic_words(b)
    small, big = sorted((wa, wb), key=len)
    return wa == wb or (small <= big and bool(small - GENERIC_TOPIC_WORDS))


class Input(BaseModel):
    project_id: str = "alpha"
    item_id: str  # e.g. "SWGR-480V-01"
    vendor_id: str | None = None  # whose product this is, e.g. "V-A"
    spec_path: str
    product_paths: list[str]  # datasheets / submittals from the supplier
    two_pass: bool = True  # Pass 1 extracts all spec requirements; Pass 2 checks each one
    enable_self_repair: bool = True  # Auto-retry once if any quote fails verbatim verification
    max_pages_per_doc: int = 16  # For huge 40+ page catalogs, keep the most relevant pages with exact page numbers
    highlight_dir: str | None = None  # If set, renders highlighted PDF proof PNGs + HTML report


class Contradiction(BaseModel):
    """Conflicting claims found across a supplier's own documents or pages."""

    contradiction_id: str = "C-001"
    topic: str
    claim_a: str
    claim_b: str
    explanation: str
    evidence_a: Evidence
    evidence_b: Evidence
    verified: bool = False  # True only when BOTH supplier quotes exist verbatim in supplier docs


class Gap(BaseModel):
    """A missing or unclear requirement to feed into Expert 5 (Clarification Drafter)."""

    finding_id: str
    vendor_id: str | None = None
    topic: str
    status: Literal["missing", "unclear"]
    expected: str | None = None
    found: str | None = None
    priority: Priority
    question: str
    spec_evidence: list[Evidence] = Field(default_factory=list)


class Result(BaseModel):
    vendor_id: str | None
    complies: int
    deviates: int
    missing: int
    unclear: int
    verdict: Literal["passes", "fails", "needs_review"]
    gaps: list[Gap] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)
    visual_proofs: list[VisualProofRef] = Field(default_factory=list)
    repairs_attempted: int = 0
    repairs_succeeded: int = 0
    summary: str = ""


class SpecRequirement(BaseModel):
    """One atomic technical or commercial requirement extracted from the project spec."""

    req_id: str  # e.g. "R-001"
    topic: str  # snake_case short label, e.g. "system_voltage", "main_bus_material", "warranty"
    expected: str  # exact required value/condition, e.g. "480Y/277V, 3-phase, 4-wire, 60 Hz"
    spec_page: int
    spec_quote: str  # exact character-for-character quote from the spec (<= 25 words)


class SpecRequirementList(BaseModel):
    requirements: list[SpecRequirement]


class Reply(BaseModel):  # what the model must return
    findings: list[Finding]
    contradictions: list[Contradiction] = Field(default_factory=list)


class RepairReply(BaseModel):
    """Targeted repair output for findings whose quotes failed verbatim verification."""

    findings: list[Finding]


EXTRACT_SYSTEM = """You extract every verifiable technical and commercial requirement from a construction project specification (e.g., 480V electrical switchgear).

Extraction rules:
1. Extract EVERY concrete requirement into its own atomic item: voltage/phase/wire/frequency, main bus ampacity, bus bar material (copper vs aluminum), short-circuit/interrupting rating (AIC/SCCR), UL/ANSI/IEEE standards, enclosure/NEMA rating, breaker type & trip unit (LSI/LSIG), arc-flash maintenance switch, ground-fault protection, metering/communications, seismic/ambient ratings, factory testing, and warranty.
2. Split compound sentences so each distinct requirement is checked separately (e.g., separate "main_bus_ampacity" from "main_bus_material").
3. Use short snake_case topics (e.g., "system_voltage", "short_circuit_rating", "warranty").
4. Copy `spec_quote` character-for-character from a SINGLE line or table cell in the spec (keep it under 25 words so exact matching succeeds).
5. Cite the exact integer `spec_page` shown in the `<page number="...">` tag.
6. Never invent requirements that are not written in the spec."""


SYSTEM = """You check supplier product documents against a construction project specification.
For every requirement in the spec, find the matching value in the supplier documents and mark it:
- "complies": supplier explicitly meets or exceeds the spec requirement (including equivalent units, e.g., 65,000 A == 65 kA, 36 months == 3 years, 0.48 kV == 480 V).
- "deviates": supplier explicitly states a lower, conflicting, or incompatible value (e.g., 3-year warranty vs 5-year required, aluminum bus vs copper required, NEMA 1 vs NEMA 3R required, 42 kA vs 65 kA required).
- "missing": supplier documents do not mention this requirement at all. Set `found` to null (never guess!).
- "unclear": supplier wording is ambiguous, conditional ("optional", "available on request", "consult factory"), unreadable, or conflicting across pages. Set confidence below 0.7 and `needs_human` to true.

Evidence rules (STRICT):
1. Quote text EXACTLY as it appears in the document, character-for-character, from a single line or table cell. Keep quotes short (under 25 words).
2. Cite the exact `doc_id`, `file`, and integer `page` shown in the `<document>` and `<page>` tags.
3. For "complies" and "deviates": include AT LEAST TWO evidence items — one quote from the spec document AND one quote from the supplier document.
4. For "missing": include ONLY the quote from the spec document, and set `found` to null.
5. For "unclear": include the spec quote plus any ambiguous supplier quote if present.
6. Never invent values, model numbers, standards, warranties, or sources. When in doubt, use "unclear" with confidence <= 0.5 and `needs_human: true`.
7. Check unit conversions carefully (kA vs A, kV vs V, months vs years, inches vs mm) and state the conversion in `explanation`.
8. When a `<tables>` block appears on a page, use it to read multi-column row/column ratings accurately, while copying verbatim cell or line text from the page for `quote`.
9. INTERNAL CONTRADICTION CHECK: Scan across ALL pages and ALL supplier documents (e.g., brochure vs submittal sheet, main table vs footnotes). If the supplier contradicts itself on any topic (e.g., 5-year warranty on one page vs 3-year warranty on another, or copper vs aluminum bus), add a `Contradiction` entry with BOTH exact supplier quotes (`evidence_a` and `evidence_b`), and mark the corresponding finding `"unclear"` with `needs_human: true`."""


REPAIR_SYSTEM = """You repair ONLY the specific findings whose evidence quotes failed verbatim verification against the source documents.

Repair rules:
1. Keep the exact same `finding_id` and `topic` for each finding you are repairing.
2. Replace paraphrased, truncated, or wrong-page quotes with EXACT character-for-character substrings copied from a single line in the provided `<document>` text (under 25 words).
3. For "complies" or "deviates", provide BOTH a verbatim spec quote (`doc_id` of spec) AND a verbatim supplier quote (`doc_id` of supplier).
4. If you genuinely cannot find supporting text in the supplier documents, DO NOT invent a quote: change `status` to "missing" (with `found: null` and spec quote only) or "unclear" (with `needs_human: true` and confidence <= 0.5)."""


def _has_word(words: set[str], keys: tuple[str, ...]) -> bool:
    """A word equals a key, or starts with a key longer than 3 letters ("interrupting", "breakers")."""
    return any(w == k or (len(k) > 3 and w.startswith(k)) for w in words for k in keys)


def _classify_priority(topic: str) -> Priority:
    # Whole words, not substrings: "ul" was matching "insulation" and "modular".
    norm = topic.strip().lower().replace("-", "_").replace(" ", "_")
    words = _topic_words(norm)
    if norm in BLOCKING_TOPICS or _has_word(words, ("voltage", "bus", "aic", "sccr", "short", "interrupt", "ul", "ansi", "nema", "enclosure", "breaker", "warranty", "seismic")):
        return "blocking"
    if norm in IMPORTANT_TOPICS or _has_word(words, ("meter", "metering", "comm", "communications", "arc", "trip", "ground", "test", "testing", "lead")):
        return "important"
    return "minor"


def _draft_gap_question(finding: Finding, spec_doc_id: str) -> str:
    """A question for the vendor. It quotes only verified text from the documents, never the
    model's own summary (`found` / `expected`), so the vendor is never told it said something it didn't."""
    label = finding.topic.replace("_", " ")
    spec_q = next((ev for ev in finding.evidence if ev.verified and ev.doc_id == spec_doc_id), None)
    supp_q = next((ev for ev in finding.evidence if ev.verified and ev.doc_id != spec_doc_id), None)
    requires = f' The spec requires: "{spec_q.quote}"' if spec_q else ""
    if finding.status == "missing":
        return f"Please confirm your product's {label} and provide supporting datasheet documentation.{requires}"
    states = f' Your submittal states: "{supp_q.quote}" ({supp_q.file} p.{supp_q.page}).' if supp_q else ""
    return f"Please clarify your product's {label} so we can confirm compliance.{states}{requires}"


def post_process_findings(
    findings: list[Finding],
    spec_doc: Document,
    product_docs: list[Document],
) -> list[Finding]:
    """Verify quotes against documents and enforce strict anti-hallucination guardrails."""
    docs_by_id = {d.doc_id: d for d in [spec_doc, *product_docs]}
    product_doc_ids = {d.doc_id for d in product_docs}

    verified = _verify_strict(findings, docs_by_id)

    used_ids = {f.finding_id for f in verified if f.finding_id}
    seen_ids: set[str] = set()
    for finding in verified:
        # Ensure clean, unique finding IDs.
        if not finding.finding_id or finding.finding_id in seen_ids:
            finding.finding_id = _fresh_id(used_ids)
        seen_ids.add(finding.finding_id)

        # Rule 4: a missing value must always be null, never a guess.
        # A missing requirement always needs someone to ask the vendor, so it always goes to a person
        # (otherwise the output could say "no human needed" next to a needs_review verdict).
        if finding.status == "missing":
            finding.found = None
            finding.needs_human = True

        # Always escalate unclear findings to a human.
        if finding.status == "unclear":
            finding.needs_human = True

        spec_ev_ok = any(ev.verified and ev.doc_id == spec_doc.doc_id for ev in finding.evidence)
        supplier_ev_ok = any(ev.verified and ev.doc_id in product_doc_ids for ev in finding.evidence)

        if finding.status in ("complies", "deviates"):
            if not (spec_ev_ok and supplier_ev_ok):
                finding.confidence = min(finding.confidence, 0.3)
                finding.needs_human = True
                missing_side = []
                if not spec_ev_ok:
                    missing_side.append("spec")
                if not supplier_ev_ok:
                    missing_side.append("supplier")
                note = f" [Flagged: missing verified {' & '.join(missing_side)} quote]"
                if note not in finding.explanation:
                    finding.explanation = finding.explanation.rstrip() + note
            else:
                spec_quotes = [ev.quote for ev in finding.evidence if ev.verified and ev.doc_id == spec_doc.doc_id]
                lines = " ".join(_source_lines(ev, docs_by_id) for ev in finding.evidence
                                 if ev.verified and ev.doc_id in product_doc_ids)
                if not _about_topic(finding, lines, spec_quotes):
                    finding.confidence = min(finding.confidence, 0.5)
                    finding.needs_human = True
                    note = " [Flagged: the supplier quote comes from a line about something else]"
                    if note not in finding.explanation:
                        finding.explanation = finding.explanation.rstrip() + note

        # Deterministic conditional-clause trap detector:
        # Never allow "complies" if the supplier says "optional" / "consult factory" / "by others"
        # while the spec itself did not make the requirement optional. Nor "deviates": an item the
        # vendor offers as an option is a question for the vendor (SYSTEM rule: conditional wording
        # is "unclear"), not a reason to fail the vendor and drop it from bid leveling.
        if finding.status in ("complies", "deviates"):
            # Spec side: verified spec quotes only. The model's own `expected` text ("native, not
            # optional, Modbus") could otherwise switch the check off.
            spec_text = _normalize(" ".join(
                ev.quote for ev in finding.evidence if ev.verified and ev.doc_id == spec_doc.doc_id
            ))
            supplier_text = _normalize(" ".join(
                [finding.found or ""]
                + [_source_lines(ev, docs_by_id) if ev.verified else ev.quote
                   for ev in finding.evidence if ev.doc_id in product_doc_ids]
            ))
            hit = next(
                (m.group(0) for pattern in CONDITIONAL_PATTERNS
                 if (m := pattern.search(supplier_text)) and not pattern.search(spec_text)),
                None,
            )
            if hit is not None:
                finding.status = "unclear"
                finding.confidence = min(finding.confidence, 0.6)
                finding.needs_human = True
                note = f" [Flagged: supplier wording is conditional ('{hit}') — verify inclusion]"
                if note not in finding.explanation:
                    finding.explanation = finding.explanation.rstrip() + note

        # Deterministic numeric/unit cross-checker (flag-only, verified quotes only, never approves).
        check_finding_units(finding, spec_doc.doc_id, product_doc_ids)

        if finding.status == "missing":
            if not spec_ev_ok:
                finding.confidence = min(finding.confidence, 0.3)
                finding.needs_human = True

    return verified


def _verify_single_evidence(ev: Evidence, docs_by_id: dict[str, Document]) -> bool:
    """Verify a single Evidence quote against docs_by_id, correcting page number if found."""
    ev.verified = False
    doc = docs_by_id.get(ev.doc_id)
    if doc is None:
        return False
    candidates = list(range(1, len(doc.pages) + 1))
    if ev.page in candidates:
        candidates.remove(ev.page)
        candidates.insert(0, ev.page)
    for number in candidates:
        if quote_found(ev.quote, doc.pages[number - 1]):
            if re.search(r"\d", ev.quote):  # numbers must be copied exactly (see _verify_strict)
                page = _exact_page(ev.quote, doc, number)
                if page is None:
                    return False
                number = page
            ev.verified, ev.page = True, number
            return True
    return False


def verify_contradictions(
    contradictions: list[Contradiction],
    product_docs: list[Document],
) -> list[Contradiction]:
    """Verify both conflicting quotes exist verbatim in supplier documents."""
    supplier_by_id = {d.doc_id: d for d in product_docs}
    verified_list: list[Contradiction] = []
    for idx, item in enumerate(contradictions, start=1):
        item.contradiction_id = f"C-{idx:03d}"
        ok_a = _verify_single_evidence(item.evidence_a, supplier_by_id)
        ok_b = _verify_single_evidence(item.evidence_b, supplier_by_id)
        # Ensure the two quotes actually point to distinct locations or distinct text.
        distinct = (
            item.evidence_a.doc_id != item.evidence_b.doc_id
            or item.evidence_a.page != item.evidence_b.page
            or item.evidence_a.quote.strip().lower() != item.evidence_b.quote.strip().lower()
        )
        # Two quotes that exist aren't a contradiction by themselves: "65,000 A" and "(65 kA)" from the
        # same line say the same thing, and a verified "contradiction" turns a pass into needs_review.
        same_line = ok_a and ok_b and (
            _source_lines(item.evidence_a, supplier_by_id) == _source_lines(item.evidence_b, supplier_by_id))
        item.verified = bool(ok_a and ok_b and distinct and not same_line
                             and not _same_values(item.evidence_a.quote, item.evidence_b.quote))
        if item.verified:
            verified_list.append(item)
    return verified_list


def _same_values(a: str, b: str) -> bool:
    """Both quotes state the same quantities (65,000 A == 65 kA), so they don't conflict."""
    qa, qb = _extract_quantities(a), _extract_quantities(b)
    common = qa.keys() & qb.keys()
    return bool(common) and all(
        {round(q.value, 3) for q in qa[d]} == {round(q.value, 3) for q in qb[d]} for d in common)


def apply_contradictions(
    findings: list[Finding],
    contradictions: list[Contradiction],
) -> list[Finding]:
    """Escalate any finding whose topic has a verified internal supplier contradiction."""
    if not contradictions:
        return findings

    for c in contradictions:
        if not c.verified:
            continue
        for f in findings:
            if _topics_match(c.topic, f.topic):
                f.status = "unclear"
                f.needs_human = True
                f.confidence = min(f.confidence, 0.5)
                note = (
                    f" [Supplier contradiction {c.contradiction_id}: "
                    f"\"{c.evidence_a.quote}\" ({c.evidence_a.doc_id} p.{c.evidence_a.page}) vs "
                    f"\"{c.evidence_b.quote}\" ({c.evidence_b.doc_id} p.{c.evidence_b.page})]"
                )
                if note not in f.explanation:
                    f.explanation = f.explanation.rstrip() + note
    return findings


def _finding_needs_repair(finding: Finding, spec_doc_id: str, product_doc_ids: set[str]) -> bool:
    """True when a finding has unverified quotes or is missing a required side of evidence."""
    if not finding.evidence or any(not ev.verified for ev in finding.evidence):
        return True
    spec_ok = any(ev.verified and ev.doc_id == spec_doc_id for ev in finding.evidence)
    supp_ok = any(ev.verified and ev.doc_id in product_doc_ids for ev in finding.evidence)
    if finding.status in ("complies", "deviates"):
        return not (spec_ok and supp_ok)
    if finding.status == "missing":
        return not spec_ok
    return False


def repair_unverified_findings(
    findings: list[Finding],
    spec_doc: Document,
    product_docs: list[Document],
    max_pages_per_doc: int = 16,
):
    """Run one targeted repair pass for findings whose quotes failed verification.

    Returns (updated_findings, repair_llm_result_or_None, attempted_count, succeeded_count).
    """
    product_doc_ids = {d.doc_id for d in product_docs}
    broken = [f for f in findings if _finding_needs_repair(f, spec_doc.doc_id, product_doc_ids)]
    if not broken:
        return findings, None, 0, 0

    broken_summary = "\n".join(
        f"- {f.finding_id} | topic={f.topic} | status={f.status} | expected={f.expected} | "
        f"found={f.found} | bad_quotes={[(e.doc_id, e.page, e.quote, e.verified) for e in f.evidence]}"
        for f in broken
    )
    query_text = " ".join(f"{f.topic} {f.expected or ''} {f.found or ''}" for f in broken)
    docs_prompt = "\n\n".join(
        [
            spec_doc.to_prompt(),
            *(format_doc_for_prompt(d, query_text, max_pages_per_doc) for d in product_docs),
        ]
    )
    repair_prompt = (
        f"{docs_prompt}\n\n"
        f"The following finding(s) failed verbatim quote verification. Repair ONLY these findings "
        f"with exact character-for-character quotes copied from the documents above:\n{broken_summary}"
    )

    try:
        repair_llm = ask_structured(REPAIR_SYSTEM, repair_prompt, RepairReply)
    except Exception:
        # Self-repair is best-effort and must never crash an already-completed run.
        return findings, None, len(broken), 0
    repaired_processed = post_process_findings(repair_llm.parsed.findings, spec_doc, product_docs)
    repaired_by_id = {f.finding_id: f for f in repaired_processed}

    # A repair may only replace a finding that was sent for repair, on the same topic, and only if
    # every quote now checks out. It may make a finding more cautious (missing / unclear), but if it
    # flips the answer (deviates -> complies, or the reverse) a person decides: before, a repair turned
    # a verified aluminum-bus "deviates" into "complies" and the vendor passed.
    def _same_topic(a: Finding, b: Finding) -> bool:
        return _topic_words(a.topic) == _topic_words(b.topic)

    broken_ids = {f.finding_id for f in broken}
    succeeded = 0
    merged: list[Finding] = []
    for orig in findings:
        cand = repaired_by_id.get(orig.finding_id) if orig.finding_id in broken_ids else None
        if cand is None or not _same_topic(orig, cand) or _finding_needs_repair(cand, spec_doc.doc_id, product_doc_ids):
            merged.append(orig)
            continue
        if cand.status != orig.status and cand.status in ("complies", "deviates"):
            note = f" [Repair changed the answer from {orig.status} to {cand.status}; a person must decide]"
            cand.status, cand.needs_human = "unclear", True
            cand.confidence = min(cand.confidence, 0.5)
            cand.explanation = cand.explanation.rstrip() + note
        merged.append(cand)
        succeeded += 1

    return merged, repair_llm, len(broken), succeeded


def build_gaps(
    findings: list[Finding],
    vendor_id: str | None,
    spec_doc_id: str,
    contradictions: list[Contradiction] | None = None,
) -> list[Gap]:
    """Extract every missing/unclear finding and verified contradiction into a prioritized gap list."""
    priority_rank = {"blocking": 0, "important": 1, "minor": 2}
    gaps: list[Gap] = []
    covered_topics: set[str] = set()
    for finding in findings:
        if finding.status not in ("missing", "unclear"):
            continue
        covered_topics.add(finding.topic.strip().lower())
        spec_evidence = [ev for ev in finding.evidence if ev.doc_id == spec_doc_id]
        gaps.append(
            Gap(
                finding_id=finding.finding_id,
                vendor_id=vendor_id,
                topic=finding.topic,
                status=finding.status,
                expected=finding.expected,
                found=finding.found,
                priority=_classify_priority(finding.topic),
                question=_draft_gap_question(finding, spec_doc_id),
                spec_evidence=spec_evidence,
            )
        )

    for c in contradictions or []:
        if not c.verified:
            continue
        if c.topic.strip().lower() in covered_topics:
            continue
        gaps.append(
            Gap(
                finding_id=c.contradiction_id,
                vendor_id=vendor_id,
                topic=c.topic,
                status="unclear",
                expected=None,
                found=f"{c.evidence_a.quote} vs {c.evidence_b.quote}",
                priority="blocking",
                question=(
                    f"Your documents contain conflicting statements on {c.topic.replace('_', ' ')}: "
                    f"\"{c.evidence_a.quote}\" ({c.evidence_a.file} p.{c.evidence_a.page}) vs "
                    f"\"{c.evidence_b.quote}\" ({c.evidence_b.file} p.{c.evidence_b.page}). "
                    f"Please confirm in writing which applies to this quote."
                ),
                spec_evidence=[c.evidence_a, c.evidence_b],
            )
        )

    gaps.sort(key=lambda g: (priority_rank[g.priority], g.finding_id))
    return gaps


def compute_verdict(
    findings: list[Finding],
    contradictions: list[Contradiction] | None = None,
) -> tuple[dict[str, int], Literal["passes", "fails", "needs_review"], str]:
    """Compute status counts, overall verdict, and a concise human-readable summary."""
    counts = {
        s: sum(f.status == s for f in findings)
        for s in ("complies", "deviates", "missing", "unclear")
    }
    verified_contradictions = [c for c in (contradictions or []) if c.verified]
    contradiction_note = (
        f" Detected {len(verified_contradictions)} supplier internal contradiction(s)."
        if verified_contradictions
        else ""
    )
    if not findings:
        return counts, "needs_review", "No requirements were evaluated; manual review required." + contradiction_note
    # Only a confirmed deviation fails a vendor: one a person doesn't need to check (verified quotes
    # on both sides, confidence at or above the threshold, no unit-check flag). A doubtful one means review.
    confirmed = [f for f in findings if f.status == "deviates" and not f.needs_human]
    if confirmed:
        deviated = ", ".join(f.topic for f in confirmed)
        return (
            counts,
            "fails",
            f"Fails spec on {len(confirmed)} requirement(s): {deviated}. "
            f"({counts['complies']} complies, {counts['missing']} missing, {counts['unclear']} unclear.)"
            + contradiction_note,
        )
    if counts["missing"] or counts["unclear"] or verified_contradictions or any(f.needs_human for f in findings):
        flagged_topics = ", ".join(
            f.topic for f in findings if f.status in ("missing", "unclear") or f.needs_human
        )
        return (
            counts,
            "needs_review",
            f"No confirmed deviations, but needs review on: {flagged_topics or 'contradictions'}. "
            f"({counts['complies']} complies, {counts['missing']} missing, {counts['unclear']} unclear.)"
            + contradiction_note,
        )
    return (
        counts,
        "passes",
        f"Passes all {counts['complies']} verified spec requirements with zero deviations or gaps.",
    )


def format_doc_for_prompt(
    doc: Document,
    query_text: str,
    max_pages: int = 16,
    include_tables: bool = True,
) -> str:
    """Format a document for the LLM prompt with optional table extraction.

    Keeps all pages when len(doc.pages) <= max_pages. For large manufacturer catalogs
    (e.g., 40+ pages), selects pages 1-2 plus the highest-scoring pages by keyword overlap
    with `query_text`, while preserving exact original `<page number="...">` tags so
    `shared.proof.verify` and visual PDF highlighting stay 100% accurate.
    """
    if len(doc.pages) <= max_pages:
        selected_pages = list(range(1, len(doc.pages) + 1))
    else:
        raw_terms = re.findall(r"[a-z0-9]{3,}", query_text.lower())
        stop = {"the", "and", "for", "with", "from", "shall", "that", "this", "are", "per", "not", "all", "page"}
        terms = {t for t in raw_terms if t not in stop}

        scored: list[tuple[int, int]] = []
        for page_num, text in enumerate(doc.pages, start=1):
            low = text.lower()
            score = sum(1 for term in terms if term in low)
            scored.append((score, page_num))

        # Always keep pages 1-2 (title/overview/ratings summary), then highest-scoring pages.
        chosen = {1, 2} if len(doc.pages) >= 2 else {1}
        for _score, page_num in sorted(scored, key=lambda x: (-x[0], x[1])):
            if len(chosen) >= max_pages:
                break
            chosen.add(page_num)
        selected_pages = sorted(chosen)

    tables_by_page = (
        extract_page_tables(doc.path, selected_pages)
        if include_tables and doc.path.suffix.lower() == ".pdf"
        else {}
    )

    unit = "line" if doc.path.suffix.lower() == ".csv" else "page"
    extra = f' total_pages="{len(doc.pages)}"' if len(selected_pages) < len(doc.pages) else ""
    parts = [f'<document doc_id="{doc.doc_id}" file="{doc.path.name}"{extra}>']
    if extra:
        parts.append(f"<note>Only {len(selected_pages)} of {len(doc.pages)} pages are shown. A requirement not "
                     f"found here may be on a page not shown: mark it missing with confidence at most 0.5.</note>")
    for page_num in selected_pages:
        body = doc.pages[page_num - 1].strip()
        page_tables = tables_by_page.get(page_num)
        if page_tables:
            tables_str = "\n\n".join(page_tables)
            body = f"{body}\n\n<tables>\n{tables_str}\n</tables>"
        parts.append(f'<{unit} number="{page_num}">\n{body}\n</{unit}>')
    parts.append("</document>")
    return "\n".join(parts)


def _load_unique_docs(spec_path: str, product_paths: list[str]) -> tuple[Document, list[Document]]:
    """Load spec and product docs, guaranteeing unique doc_ids even if filenames repeat."""
    used: set[str] = set()

    def _load_one(path: str) -> Document:
        doc = load(path)
        base = doc.doc_id
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        doc.doc_id = candidate
        return doc

    spec_doc = _load_one(spec_path)
    product_docs = [_load_one(p) for p in product_paths]
    return spec_doc, product_docs


def _uncovered(
    requirements: list[SpecRequirement],
    findings: list[Finding],
    spec_doc: Document,
) -> list[SpecRequirement]:
    """Requirements no finding checks.

    Loose matching hid skipped requirements: a finding named "breaker" counted as checking
    "main_breaker_trip_unit". Now a requirement is covered only by a finding with the same topic,
    or one that cites the same spec line.
    """

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")

    covered_topics = {_norm(f.topic) for f in findings}
    cited = [_normalize(ev.quote) for f in findings for ev in f.evidence if ev.doc_id == spec_doc.doc_id]

    def _covered(req: SpecRequirement) -> bool:
        line = _normalize(req.spec_quote)
        return _norm(req.topic) in covered_topics or any(
            c and line and (line in c or (len(c) >= 15 and c in line)) for c in cited
        )

    return [req for req in requirements if not _covered(req)]


def _ensure_all_requirements_covered(
    requirements: list[SpecRequirement],
    findings: list[Finding],
    spec_doc: Document,
) -> list[Finding]:
    """Ensure Pass 2 never silently drops a requirement extracted in Pass 1."""
    out = list(findings)
    used = {f.finding_id for f in out}
    for req in _uncovered(requirements, findings, spec_doc):
        out.append(
            Finding(
                finding_id=_fresh_id(used),
                topic=req.topic,
                status="unclear",
                expected=req.expected,
                found=None,
                explanation=(
                    "Requirement was extracted from the spec in Pass 1 but not evaluated in Pass 2; "
                    "flagged for manual verification."
                ),
                confidence=0.3,
                needs_human=True,
                evidence=[
                    Evidence(
                        doc_id=spec_doc.doc_id,
                        file=spec_doc.path.name,
                        page=req.spec_page,
                        quote=req.spec_quote,
                    )
                ],
            )
        )
    return out


def _checklist(requirements: list[SpecRequirement]) -> str:
    lines = [
        f"- {r.req_id} | topic={r.topic} | expected={r.expected} | "
        f'spec_page={r.spec_page} | spec_quote="{r.spec_quote}"'
        for r in requirements
    ]
    return "\n".join(lines) if lines else "(No requirements extracted)"


def _run_two_pass(
    item_id: str,
    spec_doc: Document,
    product_docs: list[Document],
    max_pages_per_doc: int = 16,
):
    """Pass 1: extract every requirement from the spec. Pass 2: check each against supplier docs."""
    extract_prompt = (
        f"{spec_doc.to_prompt()}\n\n"
        f"Extract every discrete requirement for item {item_id} from this specification."
    )
    pass1 = ask_structured(EXTRACT_SYSTEM, extract_prompt, SpecRequirementList)

    checklist = _checklist(pass1.parsed.requirements)

    query_text = "\n".join(spec_doc.pages) + "\n" + checklist
    docs_prompt = "\n\n".join(
        [spec_doc.to_prompt(), *(format_doc_for_prompt(d, query_text, max_pages_per_doc) for d in product_docs)]
    )
    eval_prompt = (
        f"{docs_prompt}\n\n"
        f"The first document ({spec_doc.doc_id}) is the project specification. "
        f"The remaining document(s) are supplier product submittals/datasheets for item {item_id}.\n\n"
        f"Evaluate EVERY requirement in the checklist below (produce one Finding per requirement, "
        f"using sequential finding_ids F-001, F-002, ..., and each requirement's topic exactly as written):\n{checklist}"
    )
    pass2 = ask_structured(SYSTEM, eval_prompt, Reply)
    results = [pass1, pass2]

    # Models sometimes stop before the end of a long checklist (on Groq, Pass 2 skipped the last
    # 3-4 requirements in every test case). Ask once more about just those; whatever is still
    # skipped is flagged "unclear" below, as before.
    skipped = _uncovered(pass1.parsed.requirements, pass2.parsed.findings, spec_doc)
    if skipped:
        retry_prompt = (
            f"{docs_prompt}\n\n"
            f"The first document ({spec_doc.doc_id}) is the project specification. "
            f"The remaining document(s) are supplier product submittals/datasheets for item {item_id}.\n\n"
            f"Evaluate ONLY these requirements (one Finding each, with each requirement's topic exactly "
            f"as written):\n{_checklist(skipped)}"
        )
        try:
            retry = ask_structured(SYSTEM, retry_prompt, Reply)
            # keep only answers about the requirements we asked about (no second copy of others)
            extra = [f for f in retry.parsed.findings
                     if len(_uncovered(skipped, [f], spec_doc)) < len(skipped)]
            extra_contradictions = list(getattr(retry.parsed, "contradictions", []))
        except Exception:
            retry = None  # best effort: the skipped requirements are flagged for a person below
        if retry is not None:
            used = {f.finding_id for f in pass2.parsed.findings}
            for finding in extra:
                finding.finding_id = _fresh_id(used)
            pass2.parsed.findings += extra
            pass2.parsed.contradictions += extra_contradictions
            results.append(retry)

    pass2.parsed.findings = _ensure_all_requirements_covered(
        pass1.parsed.requirements, pass2.parsed.findings, spec_doc
    )
    return combine_llm_results(results, pass2.parsed)


def _run_single_pass(
    item_id: str,
    spec_doc: Document,
    product_docs: list[Document],
    max_pages_per_doc: int = 16,
):
    query_text = "\n".join(spec_doc.pages)
    docs_prompt = "\n\n".join(
        [spec_doc.to_prompt(), *(format_doc_for_prompt(d, query_text, max_pages_per_doc) for d in product_docs)]
    )
    prompt = (
        f"{docs_prompt}\n\n"
        f"The first document ({spec_doc.doc_id}) is the spec. "
        f"Check every requirement for item {item_id} against the supplier document(s)."
    )
    return ask_structured(SYSTEM, prompt, Reply)


def run(inp: Input) -> AgentOutput[Result]:
    started = time.perf_counter()
    spec_doc, product_docs = _load_unique_docs(inp.spec_path, inp.product_paths)

    if inp.two_pass:
        llm = _run_two_pass(inp.item_id, spec_doc, product_docs, inp.max_pages_per_doc)
    else:
        llm = _run_single_pass(inp.item_id, spec_doc, product_docs, inp.max_pages_per_doc)

    findings = post_process_findings(llm.parsed.findings, spec_doc, product_docs)

    repairs_attempted = 0
    repairs_succeeded = 0
    if inp.enable_self_repair:
        findings, repair_llm, repairs_attempted, repairs_succeeded = repair_unverified_findings(
            findings, spec_doc, product_docs, inp.max_pages_per_doc
        )
        if repair_llm is not None:
            llm = combine_llm_results([llm, repair_llm], llm.parsed)

    contradictions = verify_contradictions(llm.parsed.contradictions, product_docs)
    findings = apply_contradictions(findings, contradictions)

    trimmed = [d.path.name for d in product_docs if len(d.pages) > inp.max_pages_per_doc]
    if trimmed:
        for f in findings:
            if f.status == "missing":
                note = f" [Only part of {', '.join(trimmed)} was checked; it may be on a page not shown]"
                if note not in f.explanation:
                    f.explanation = f.explanation.rstrip() + note

    counts, verdict, summary = compute_verdict(findings, contradictions)
    gaps = build_gaps(findings, inp.vendor_id, spec_doc.doc_id, contradictions)

    visual_proofs: list[VisualProofRef] = []
    if inp.highlight_dir:
        visual_proofs = render_visual_proofs(
            findings=findings,
            docs=[spec_doc, *product_docs],
            output_dir=inp.highlight_dir,
            item_id=inp.item_id,
            vendor_id=inp.vendor_id,
            verdict=verdict,
            contradictions=contradictions,
        )

    result = Result(
        vendor_id=inp.vendor_id,
        verdict=verdict,
        gaps=gaps,
        contradictions=contradictions,
        visual_proofs=visual_proofs,
        repairs_attempted=repairs_attempted,
        repairs_succeeded=repairs_succeeded,
        summary=summary,
        **counts,
    )
    output = build_output(
        "spec_compliance",
        inp.project_id,
        inp.item_id,
        findings,
        result,
        started,
        llm,
    )
    if verdict == "needs_review" and not output.needs_human:
        # e.g. a verified contradiction that matches no finding: build_output only looks at findings.
        output.needs_human, output.human_reason = True, summary
    return output


if __name__ == "__main__":
    output = run(Input.model_validate_json(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print(output.model_dump_json(indent=2))
