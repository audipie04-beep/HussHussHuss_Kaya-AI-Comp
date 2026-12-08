"""Shared JSON format. Every agent returns an AgentOutput.

Changing this file affects all three agents: tell the team first.
"""

import time
from datetime import datetime
from typing import Generic, Literal, TypeVar
from uuid import uuid4

from pydantic import BaseModel, Field, computed_field

Status = Literal["complies", "deviates", "missing", "unclear"]


class Evidence(BaseModel):
    doc_id: str
    file: str
    page: int | None = None  # PDF/text page (1 = first page). For CSV files: the line number.
    quote: str  # exact text copied from the document
    verified: bool = False  # set by shared.proof.verify, never trusted from the model

    @computed_field  # type: ignore[prop-decorator]
    @property
    def location(self) -> str | None:
        """Where the quote is, in words: "page 3" for PDFs and text files, "row 12" for CSV files.
        A CSV's `page` is its line in the file, header = row 1, the way a spreadsheet numbers rows."""
        if self.page is None:
            return None
        return f"{'row' if self.file.lower().endswith('.csv') else 'page'} {self.page}"


class Finding(BaseModel):
    finding_id: str
    topic: str  # short label, e.g. "warranty", "freight", "lead_time"
    status: Status
    expected: str | None = None
    found: str | None = None
    explanation: str
    confidence: float = Field(ge=0, le=1)
    needs_human: bool = False
    evidence: list[Evidence]


ResultT = TypeVar("ResultT", bound=BaseModel)


class AgentOutput(BaseModel, Generic[ResultT]):
    agent: str
    run_id: str
    project_id: str
    item_id: str
    findings: list[Finding]
    result: ResultT  # agent-specific part
    overall_confidence: float
    needs_human: bool
    human_reason: str | None = None
    model: str | None = None  # None when no AI model was used
    cost_usd: float = 0.0
    tokens_in: int = 0  # prompt tokens over all model calls; 0 when no AI model was used
    tokens_out: int = 0  # reply tokens (including thinking) over all model calls
    time_seconds: float = 0.0


def build_output(
    agent: str,
    project_id: str,
    item_id: str,
    findings: list[Finding],
    result: ResultT,
    started: float,
    llm=None,
) -> AgentOutput[ResultT]:
    """Wrap an agent's findings and result in the shared envelope.

    `started` is a time.perf_counter() value taken when the agent began.
    `llm` is the LLMResult from shared.llm.ask, or None if no model was called.
    """
    flagged = [f for f in findings if f.needs_human]
    if not findings:
        reason = "No findings produced"
    elif flagged:
        reason = "Check: " + ", ".join(f.topic for f in flagged[:5])
    else:
        reason = None
    return AgentOutput[type(result)](
        agent=agent,
        run_id=f"{agent}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:4]}",
        project_id=project_id,
        item_id=item_id,
        findings=findings,
        result=result,
        overall_confidence=round(min((f.confidence for f in findings), default=0.0), 2),
        needs_human=reason is not None,
        human_reason=reason,
        model=llm.model if llm else None,
        cost_usd=round(llm.cost_usd, 4) if llm else 0.0,
        tokens_in=getattr(llm, "tokens_in", 0) if llm else 0,
        tokens_out=getattr(llm, "tokens_out", 0) if llm else 0,
        time_seconds=round(time.perf_counter() - started, 2),
    )
