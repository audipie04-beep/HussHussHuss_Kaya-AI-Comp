"""Spec Compliance Checker (owner: Kasak).

Checks a supplier's product documents against the project spec, requirement by requirement.
Run: python -m agents.spec_compliance.agent path/to/input.json
"""

import sys
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from shared.documents import load
from shared.llm import ask
from shared.proof import verify
from shared.schemas import AgentOutput, Finding, build_output


class Input(BaseModel):
    project_id: str = "alpha"
    item_id: str  # e.g. "SWGR-480V-01"
    vendor_id: str | None = None  # whose product this is, e.g. "V-A"
    spec_path: str
    product_paths: list[str]  # datasheets / submittals from the supplier


class Result(BaseModel):
    vendor_id: str | None
    complies: int
    deviates: int
    missing: int
    unclear: int
    verdict: Literal["passes", "fails", "needs_review"]


class Reply(BaseModel):  # what the model must return
    findings: list[Finding]


SYSTEM = """You check supplier product documents against a construction project specification.
For every requirement in the spec, find the matching value in the supplier documents and mark it:
complies, deviates, missing (not stated by the supplier) or unclear.
Evidence rules:
- Quote text exactly as it appears, copied character for character. Keep quotes short (under 30 words).
- Cite the doc_id and page number shown in the documents.
- For complies/deviates, give one quote from the spec and one from the supplier document.
- For missing, quote only the spec requirement.
- Never invent values, model numbers or sources. If unsure, use "unclear" and a low confidence."""

# TODO (Kasak): improve requirement extraction, add test cases, tune confidence.


def run(inp: Input) -> AgentOutput[Result]:
    started = time.perf_counter()
    docs = [load(inp.spec_path), *(load(p) for p in inp.product_paths)]
    prompt = "\n\n".join(d.to_prompt() for d in docs)
    prompt += f"\n\nThe first document is the spec. Check item {inp.item_id} against it."
    llm = ask(SYSTEM, prompt, Reply)
    findings = verify(llm.parsed.findings, {d.doc_id: d for d in docs})

    counts = {s: sum(f.status == s for f in findings) for s in ("complies", "deviates", "missing", "unclear")}
    if counts["deviates"]:
        verdict = "fails"
    elif counts["missing"] or counts["unclear"] or any(f.needs_human for f in findings):
        verdict = "needs_review"
    else:
        verdict = "passes"
    result = Result(vendor_id=inp.vendor_id, verdict=verdict, **counts)
    return build_output("spec_compliance", inp.project_id, inp.item_id, findings, result, started, llm)


if __name__ == "__main__":
    output = run(Input.model_validate_json(Path(sys.argv[1]).read_text()))
    print(output.model_dump_json(indent=2))
