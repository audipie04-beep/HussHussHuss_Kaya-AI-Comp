"""Clarification Drafter (Expert 5 — Bonus).

Turns every missing, unclear, or contradictory item from Expert 1 (Spec Compliance),
the questions Expert 2 (Bid Leveler) asks each vendor, and late deliveries from Expert 3
(Delivery Risk) into prioritized supplier clarification questions and ready-to-review draft
RFI emails citing the exact document, page, and quote.

Sources:
- Spec compliance: contradictions, then each missing/unclear finding (asked with the spec
  agent's own gap question when it wrote one), then each deviation (asks whether the vendor
  can offer a compliant option).
- Bid leveler: its own per-vendor questions (result.questions), which already leave out
  vendors that fail the spec. The spec questions it copies in are not asked twice. Older
  outputs without result.questions fall back to its missing/unclear findings; the vendor is
  read from the topic ("V-B/freight"), and findings that name no vendor are skipped.
- Delivery risk: each bid that may arrive after the need-by date (risk high or medium).
Only quotes the upstream agent verified are cited.

Zero-hallucination design: only asks about verified gaps, never guesses answers,
and ALWAYS sets `needs_human = True` so a buyer approves before sending.

Run: python -m agents.clarification_drafter.agent path/to/input.json
"""

from __future__ import annotations

import json
import re
import time
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from shared.schemas import AgentOutput, Evidence, Finding, build_output

Priority = Literal["blocking", "important", "minor"]
Blocks = Literal["technical_approval", "commercial_award", "schedule_confirmation", "documentation"]

BLOCKING_KEYWORDS = (
    "voltage",
    "bus",
    "ampacity",
    "current",
    "short_circuit",
    "aic",
    "sccr",
    "interrupt",
    "ul",
    "ansi",
    "standard",
    "nema",
    "enclosure",
    "breaker",
    "warranty",
    "seismic",
    "price",
    "freight",
    "tax",
    "exclusion",
    "validity",
    "lead_time",
    "delivery",
)

IMPORTANT_KEYWORDS = (
    "meter",
    "comm",
    "modbus",
    "arc",
    "erms",
    "trip",
    "ground",
    "test",
    "install",
    "payment",
    "terms",
)


# The short keywords below match whole words of a topic only ("ul" must not match "modular").
def _has(topic: str, keywords: tuple[str, ...]) -> bool:
    words = set(topic.split("_"))
    return any((k in words) if len(k) <= 4 else (k in topic) for k in keywords)


_VENDOR_TOPIC = re.compile(r"^(?P<vendor>[^/]+)/(?P<topic>.+)$")
_BID_DOC = re.compile(r"^BID-(?P<vendor>.+)-R\d+$")


class Input(BaseModel):
    project_id: str = "alpha"
    item_id: str = "SWGR-480V-01"
    project_name: str = "Project Alpha"
    buyer_name: str = "Procurement Team"
    response_due_date: str | None = None  # YYYY-MM-DD
    # Paths to JSON outputs saved from Expert 1 (spec_compliance) and/or Expert 2 (bid_leveler).
    spec_output_paths: list[str] = Field(default_factory=list)
    bid_output_paths: list[str] = Field(default_factory=list)
    # Or pass already-loaded AgentOutput dicts directly (used when chained via MCP).
    spec_outputs: list[dict[str, Any]] = Field(default_factory=list)
    bid_outputs: list[dict[str, Any]] = Field(default_factory=list)
    # Expert 3 (delivery_risk) outputs that checked bids: late bids get a schedule question.
    delivery_output_paths: list[str] = Field(default_factory=list)
    delivery_outputs: list[dict[str, Any]] = Field(default_factory=list)
    vendor_names: dict[str, str] = Field(default_factory=dict)  # vendor_id -> company name, for the greeting


class ClarificationQuestion(BaseModel):
    question_id: str
    vendor_id: str
    priority: Priority
    topic: str
    blocks: Blocks
    source_agent: str
    status: Literal["missing", "unclear", "contradiction", "deviates", "unpriced", "late"]
    question: str
    citations: list[Evidence] = Field(default_factory=list)


class DraftEmail(BaseModel):
    vendor_id: str
    subject: str
    body: str
    question_ids: list[str]
    requires_human_approval: bool = True


class Result(BaseModel):
    questions: list[ClarificationQuestion] = Field(default_factory=list)
    emails: list[DraftEmail] = Field(default_factory=list)
    vendors_contacted: int = 0
    summary: str = ""


def _priority_and_blocks(topic: str, source_agent: str, is_contradiction: bool = False) -> tuple[Priority, Blocks]:
    low = topic.strip().lower().replace("-", "_").replace(" ", "_")
    if is_contradiction:
        return "blocking", "technical_approval" if source_agent == "spec_compliance" else "commercial_award"
    if _has(low, ("finish", "paint", "color", "coat", "nameplate", "label")):
        return "minor", "documentation"
    if _has(low, ("lead_time", "delivery", "schedule")):
        return "blocking", "schedule_confirmation"
    if _has(low, ("price", "freight", "tax", "exclusion", "validity", "payment", "install")):
        return "blocking", "commercial_award"
    if _has(low, BLOCKING_KEYWORDS):
        return "blocking", "technical_approval"
    if _has(low, IMPORTANT_KEYWORDS):
        return "important", "technical_approval" if source_agent == "spec_compliance" else "commercial_award"
    return "minor", "documentation"


def _format_citation(ev: Evidence) -> str:
    page_part = f", p.{ev.page}" if ev.page is not None else ""
    quote_clean = " ".join(ev.quote.split())
    return f'{ev.file}{page_part} ("{quote_clean}")'


def _parse_evidence(raw_list: list[dict[str, Any]] | None) -> list[Evidence]:
    """The quotes the upstream agent verified; an unverified quote is never cited to a vendor."""
    parsed: list[Evidence] = []
    for item in raw_list or []:
        try:
            ev = Evidence.model_validate(item)
        except Exception:
            continue
        if ev.verified:
            parsed.append(ev)
    return parsed


def _question_from_finding(
    finding: dict[str, Any],
    vendor_id: str,
    source_agent: str,
    topic: str | None = None,
    written: str | None = None,
) -> ClarificationQuestion:
    """topic: the finding's topic without a vendor prefix. written: the upstream agent's own
    question for this gap, used instead of the template when given."""
    topic = topic or str(finding.get("topic", "unspecified_item"))
    status = str(finding.get("status", "unclear"))
    q_status = "missing" if status == "missing" else "deviates" if status == "deviates" else "unclear"
    expected = finding.get("expected")
    found = finding.get("found")
    explanation = str(finding.get("explanation", "")).strip()
    citations = _parse_evidence(finding.get("evidence"))

    priority, blocks = _priority_and_blocks(topic, source_agent)
    label = topic.replace("_", " ")

    if written:
        q_text = written
    elif q_status == "deviates":
        found_note = f" Your document states '{found}'." if found else ""
        req_note = f" The spec requires '{expected}'." if expected else ""
        q_text = (
            f"Your product does not meet the {label} requirement.{req_note}{found_note} "
            "Can you offer a compliant option, and would it change your price or lead time?"
        )
    elif q_status == "missing":
        req_note = f" (spec/scope requires: {expected})" if expected else ""
        q_text = (
            f"Your submittal does not state {label}{req_note}. "
            f"Please confirm compliance in writing and provide supporting documentation."
        )
    else:
        found_note = f" currently states '{found}'" if found else " is ambiguous"
        req_note = f" against the required '{expected}'" if expected else ""
        q_text = (
            f"Please clarify {label}: your document{found_note}{req_note}. "
            f"Confirm whether this is included in your base scope and price."
        )
        if explanation and "conditional" in explanation.lower():
            q_text += " (Noted as conditional/optional in submittal.)"

    return ClarificationQuestion(
        question_id="",  # assigned after sorting
        vendor_id=vendor_id,
        priority=priority,
        topic=topic,
        blocks=blocks,
        source_agent=source_agent,
        status=q_status,
        question=q_text,
        citations=citations,
    )


def _questions_from_spec_output(payload: dict[str, Any]) -> list[ClarificationQuestion]:
    result = payload.get("result") or {}
    vendor_id = str(result.get("vendor_id") or payload.get("vendor_id") or "UNKNOWN_VENDOR")
    questions: list[ClarificationQuestion] = []
    seen_topics: set[str] = set()

    # 1. Verified internal supplier contradictions always come first (blocking).
    for c in result.get("contradictions") or []:
        if not c.get("verified", False):
            continue
        topic = str(c.get("topic", "specification"))
        seen_topics.add(topic.strip().lower())
        ev_a = Evidence.model_validate(c["evidence_a"])
        ev_b = Evidence.model_validate(c["evidence_b"])
        priority, blocks = _priority_and_blocks(topic, "spec_compliance", is_contradiction=True)
        questions.append(
            ClarificationQuestion(
                question_id="",
                vendor_id=vendor_id,
                priority=priority,
                topic=topic,
                blocks=blocks,
                source_agent="spec_compliance",
                status="contradiction",
                question=(
                    f"Your documents contain conflicting statements on {topic.replace('_', ' ')}: "
                    f"'{c.get('claim_a')}' vs '{c.get('claim_b')}'. "
                    f"Please confirm in writing which specification applies to this quote."
                ),
                citations=[ev_a, ev_b],
            )
        )

    # 2. Every missing or unclear finding, then every deviation, from Spec Compliance.
    gap_question = {str(g.get("topic", "")).strip().lower(): g.get("question") for g in result.get("gaps") or []}
    for wanted in (("missing", "unclear"), ("deviates",)):
        for f in payload.get("findings") or []:
            if f.get("status") not in wanted:
                continue
            topic = str(f.get("topic", ""))
            if topic.strip().lower() in seen_topics:
                continue
            seen_topics.add(topic.strip().lower())
            questions.append(_question_from_finding(f, vendor_id, "spec_compliance",
                                                    written=gap_question.get(topic.strip().lower())))

    return questions


def _bid_topic(question: str) -> str:
    """Name the scope item a bid leveler question is about, from the leveler's own descriptions."""
    from agents.bid_leveler.agent import SCOPE

    low = question.lower()
    for name, (desc, _) in SCOPE.items():
        if desc.lower() in low:
            return name
    for name, words in (("price", ("price for the base scope",)), ("lead_time", ("lead time",)), ("validity", ("valid",))):
        if any(w in low for w in words):
            return name
    return "bid_terms"


def _questions_from_bid_output(payload: dict[str, Any], spec_asks: set[str]) -> list[ClarificationQuestion]:
    """spec_asks: the spec agent's questions, already asked; the leveler copies them into its own list."""
    questions: list[ClarificationQuestion] = []
    result = payload.get("result") or {}
    findings = {str(f.get("topic", "")): f for f in payload.get("findings") or []}

    if "questions" in result:  # the leveler's own per-vendor questions
        for vq in result.get("questions") or []:
            vendor_id = str(vq.get("vendor_id"))
            for text in vq.get("questions") or []:
                if " ".join(text.split()) in spec_asks:
                    continue
                topic = _bid_topic(text)
                source = findings.get(f"{vendor_id}/{topic}", {})
                # "Your bid doesn't mention it. If not, what would it cost to add?" is not stated, not unpriced.
                status = "missing" if "doesn't mention" in text else "unpriced" if "cost to add" in text else "unclear"
                priority, blocks = (("blocking" if vq.get("affects_recommendation") else "important"), "commercial_award")
                if topic in ("lead_time",):
                    priority, blocks = "blocking", "schedule_confirmation"
                questions.append(ClarificationQuestion(
                    question_id="", vendor_id=vendor_id, priority=priority, topic=topic, blocks=blocks,
                    source_agent="bid_leveler", status=status, question=text,
                    citations=_parse_evidence(source.get("evidence"))))
        return questions

    # Older outputs: missing or unclear findings. The vendor comes from the topic ("V-B/freight"),
    # an explicit vendor_id, or a bid document id ("BID-V-B-R0"); findings that name none are skipped.
    for f in payload.get("findings") or []:
        if f.get("status") not in ("missing", "unclear"):
            continue
        raw_topic = str(f.get("topic", ""))
        m = _VENDOR_TOPIC.match(raw_topic)
        vendor_id, topic = (m["vendor"], m["topic"]) if m else (str(f.get("vendor_id") or ""), raw_topic)
        if not vendor_id:
            docs = [e.get("doc_id", "") for e in f.get("evidence") or [] if isinstance(e, dict)]
            bid = next((_BID_DOC.match(d) for d in docs if _BID_DOC.match(d)), None)
            vendor_id = bid["vendor"] if bid else ""
        if not vendor_id:
            continue  # not about one vendor (e.g. the leveler's "recommendation")
        questions.append(_question_from_finding(f, vendor_id, "bid_leveler", topic=topic))

    return questions


def _questions_from_delivery_output(payload: dict[str, Any]) -> list[ClarificationQuestion]:
    """A bid that may arrive after the need-by date: ask whether the vendor can make the date."""
    questions: list[ClarificationQuestion] = []
    findings = {str(f.get("topic", "")): f for f in payload.get("findings") or []}
    for b in (payload.get("result") or {}).get("bids") or []:
        if b.get("risk") not in ("high", "medium") or not b.get("need_by"):
            continue
        vendor_id = str(b["vendor_id"])
        f = findings.get(f"{vendor_id}/delivery", {})
        bid_quotes = [e for e in _parse_evidence(f.get("evidence")) if e.doc_id.startswith("BID-")]
        quoted = f' Your bid quotes "{bid_quotes[0].quote}"' if bid_quotes else ""
        ordered = re.search(r"if ordered (\d{4}-\d{2}-\d{2})", str(f.get("found") or ""))
        when = (f" Ordered on {ordered[1]}, it would arrive {b['arrival_earliest']} to {b['arrival_latest']},"
                if ordered and b.get("arrival_earliest") else " That is")
        late = (f"up to {b['days_late']} days after" if (b.get("days_late") or 0) > 0
                else f"only {-(b.get('days_late') or 0)} days before")
        questions.append(ClarificationQuestion(
            question_id="", vendor_id=vendor_id, priority="blocking", topic="lead_time",
            blocks="schedule_confirmation", source_agent="delivery_risk", status="late",
            question=(f"We need the equipment on site by {b['need_by']}.{quoted}{when} {late} that date. "
                      + (f"Can you deliver by {b['need_by']}, and what would it cost to expedite?" if (b.get("days_late") or 0) > 0
                         else f"Can you confirm you will deliver by {b['need_by']}, or earlier?")),
            citations=bid_quotes))
    return questions


def _build_draft_email(
    vendor_id: str,
    vendor_questions: list[ClarificationQuestion],
    project_name: str,
    item_id: str,
    buyer_name: str,
    response_due_date: str | None,
    vendor_name: str | None = None,
) -> DraftEmail:
    blocking_count = sum(1 for q in vendor_questions if q.priority == "blocking")
    subject_tag = "Action Required — " if blocking_count else ""
    subject = f"{subject_tag}Clarification Request (RFI): {project_name} — {item_id} ({vendor_id})"

    due_line = (
        f"Could you please respond in writing by {response_due_date} so we can complete our evaluation?"
        if response_due_date
        else "Could you please respond in writing at your earliest convenience so we can complete our evaluation?"
    )

    lines = [
        f"Hi {vendor_name or vendor_id} Sales / Estimating Team,",
        "",
        f"Thank you for your submittal for {item_id} on {project_name}. "
        "Before we can finalize our technical and commercial review, please clarify the following item(s) "
        "(listed in priority order):",
        "",
    ]

    for idx, q in enumerate(vendor_questions, start=1):
        tag = f"[{q.priority.upper()} | {q.blocks.replace('_', ' ')}]"
        lines.append(f"{idx}. {tag} {q.topic.replace('_', ' ').title()}")
        lines.append(f"   Question: {q.question}")
        if q.citations:
            refs = "; ".join(_format_citation(ev) for ev in q.citations)
            lines.append(f"   Reference: {refs}")
        lines.append("")

    lines.extend(
        [
            due_line,
            "Please confirm whether any clarification above impacts your quoted price or lead time.",
            "",
            "Best regards,",
            buyer_name,
        ]
    )

    return DraftEmail(
        vendor_id=vendor_id,
        subject=subject,
        body="\n".join(lines),
        question_ids=[q.question_id for q in vendor_questions],
        requires_human_approval=True,
    )


def run(inp: Input) -> AgentOutput[Result]:
    started = time.perf_counter()

    spec_payloads = list(inp.spec_outputs)
    for p in inp.spec_output_paths:
        spec_payloads.append(json.loads(Path(p).read_text(encoding="utf-8")))

    bid_payloads = list(inp.bid_outputs)
    for p in inp.bid_output_paths:
        bid_payloads.append(json.loads(Path(p).read_text(encoding="utf-8")))

    delivery_payloads = list(inp.delivery_outputs)
    for p in inp.delivery_output_paths:
        delivery_payloads.append(json.loads(Path(p).read_text(encoding="utf-8")))

    all_questions: list[ClarificationQuestion] = []
    for sp in spec_payloads:
        all_questions.extend(_questions_from_spec_output(sp))
    spec_asks = {" ".join(str(g.get("question", "")).split()) for sp in spec_payloads
                 for g in (sp.get("result") or {}).get("gaps") or []}
    for bp in bid_payloads:
        all_questions.extend(_questions_from_bid_output(bp, spec_asks))
    for dp in delivery_payloads:
        all_questions.extend(_questions_from_delivery_output(dp))

    # Deduplicate by (vendor_id, source agent, normalized topic): two agents asking about the same
    # topic ask different things (spec: does it comply; leveler: is it in the price).
    priority_rank = {"blocking": 0, "important": 1, "minor": 2}
    deduped: list[ClarificationQuestion] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for q in sorted(all_questions, key=lambda x: (x.vendor_id, priority_rank[x.priority], x.topic)):
        key = (q.vendor_id, q.source_agent, q.topic.strip().lower())
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(q)

    # Global priority sort + clean Q-001 numbering.
    deduped.sort(key=lambda x: (priority_rank[x.priority], x.vendor_id, x.topic))
    for idx, q in enumerate(deduped, start=1):
        q.question_id = f"Q-{idx:03d}"

    # Group by vendor and draft one email per vendor.
    by_vendor: dict[str, list[ClarificationQuestion]] = defaultdict(list)
    for q in deduped:
        by_vendor[q.vendor_id].append(q)

    emails: list[DraftEmail] = []
    findings: list[Finding] = []
    for vendor_id in sorted(by_vendor):
        vq = by_vendor[vendor_id]
        email = _build_draft_email(
            vendor_id=vendor_id,
            vendor_questions=vq,
            project_name=inp.project_name,
            item_id=inp.item_id,
            buyer_name=inp.buyer_name,
            response_due_date=inp.response_due_date,
            vendor_name=inp.vendor_names.get(vendor_id),
        )
        emails.append(email)

        # Carry over verified citations from the vendor's questions onto the draft finding.
        vendor_evidence = [ev for q in vq for ev in q.citations]
        blocking_n = sum(1 for q in vq if q.priority == "blocking")
        findings.append(
            Finding(
                finding_id=f"F-{len(findings) + 1:03d}",
                topic=f"clarification_draft_{vendor_id}",
                status="unclear",
                expected="Human approval before sending supplier RFI email",
                found=f"{len(vq)} clarification question(s) drafted ({blocking_n} blocking)",
                explanation=(
                    f"Drafted RFI email for {vendor_id} covering {len(vq)} open item(s) "
                    f"({blocking_n} blocking). Requires buyer approval before sending."
                ),
                confidence=1.0,
                needs_human=True,  # ALWAYS require human approval before sending emails
                evidence=vendor_evidence,
            )
        )

    if not emails:
        summary = "No missing, unclear, or contradictory items found — no supplier clarification emails needed."
    else:
        summary = (
            f"Drafted {len(emails)} supplier clarification email(s) covering {len(deduped)} prioritized question(s). "
            "All drafts require human review and approval before sending."
        )

    result = Result(
        questions=deduped,
        emails=emails,
        vendors_contacted=len(emails),
        summary=summary,
    )
    output = build_output("clarification_drafter", inp.project_id, inp.item_id, findings, result, started)
    if emails:
        output.needs_human = True
        output.human_reason = f"Approve and send {len(emails)} draft clarification email(s)"
    return output


if __name__ == "__main__":
    output = run(Input.model_validate_json(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print(output.model_dump_json(indent=2))
