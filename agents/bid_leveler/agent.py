"""Bid Leveler (owner: Aditya).

Compares supplier bids on a common scope, catches hidden exclusions, and recommends a winner.
Run: python -m agents.bid_leveler.agent path/to/input.json
"""

import sys
import time
from pathlib import Path

from pydantic import BaseModel

from shared.documents import load
from shared.llm import ask
from shared.proof import verify
from shared.schemas import AgentOutput, Finding, build_output


class BidFile(BaseModel):
    vendor_id: str  # e.g. "V-A"
    path: str


class Input(BaseModel):
    project_id: str = "alpha"
    item_id: str
    bids: list[BidFile]
    # Verdicts from the spec compliance agent, by vendor: {"V-A": "fails", "V-B": "passes"}
    spec_verdicts: dict[str, str] = {}


class Bid(BaseModel):
    vendor_id: str
    price: float | None
    currency: str | None
    exclusions: list[str]  # e.g. ["freight", "installation"]
    conditions: list[str]  # e.g. ["price valid 15 days"]
    lead_time_weeks: float | None
    spec_verdict: str | None = None  # filled in from spec_verdicts, not by the model


class Result(BaseModel):
    bids: list[Bid]
    recommended_vendor_id: str | None
    reasons: list[str]


class Reply(BaseModel):  # what the model must return
    findings: list[Finding]
    bids: list[Bid]
    recommended_vendor_id: str | None
    reasons: list[str]


SYSTEM = """You level construction equipment bids so they can be compared fairly.
Line up every bid on the same scope: equipment, freight, installation, startup and testing,
warranty, taxes. For each vendor, list exclusions and conditions (validity, payment, escalation).
Create a finding for every exclusion, condition or unclear term, quoting the bid exactly
(short quote, copied character for character) with its doc_id and page.
Recommend a vendor only if the comparison is fair; otherwise set recommended_vendor_id to null
and explain why. Never invent prices, dates or terms."""

# TODO (Aditya): cost of exclusions (adjusted price), bid revision tracker, test cases.


def run(inp: Input) -> AgentOutput[Result]:
    started = time.perf_counter()
    docs = [load(b.path, doc_id=f"BID-{b.vendor_id}") for b in inp.bids]
    prompt = "\n\n".join(
        f'<bid vendor_id="{b.vendor_id}">\n{d.to_prompt()}\n</bid>' for b, d in zip(inp.bids, docs)
    )
    prompt += f"\n\nLevel these bids for item {inp.item_id}."
    llm = ask(SYSTEM, prompt, Reply)
    reply = llm.parsed
    findings = verify(reply.findings, {d.doc_id: d for d in docs})

    # Cross-check with spec compliance: never let a failing product win silently.
    for bid in reply.bids:
        bid.spec_verdict = inp.spec_verdicts.get(bid.vendor_id)
    winner = reply.recommended_vendor_id
    if winner and inp.spec_verdicts.get(winner) in ("fails", "needs_review"):
        findings.append(Finding(
            finding_id=f"X-{len(findings) + 1}",
            topic="recommended_vendor_spec_check",
            status="deviates" if inp.spec_verdicts[winner] == "fails" else "unclear",
            explanation=f"Recommended vendor {winner} has spec verdict '{inp.spec_verdicts[winner]}'.",
            confidence=1.0,
            needs_human=True,
            evidence=[],
        ))

    result = Result(bids=reply.bids, recommended_vendor_id=winner, reasons=reply.reasons)
    return build_output("bid_leveler", inp.project_id, inp.item_id, findings, result, started, llm)


if __name__ == "__main__":
    output = run(Input.model_validate_json(Path(sys.argv[1]).read_text()))
    print(output.model_dump_json(indent=2))
