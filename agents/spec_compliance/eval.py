"""Accuracy scorecard runner for Spec Compliance Checker.

Evaluates agent outputs against labeled test cases (including untouched holdout sets)
and prints a Markdown summary table for the README and pitch deck.

Run: python -m agents.spec_compliance.eval path/to/test_cases.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from agents.spec_compliance.agent import Input, Result, run
from shared.schemas import AgentOutput, Finding, Status


class EvalCase(BaseModel):
    case_id: str
    description: str = ""
    input: Input
    expected_verdict: Literal["passes", "fails", "needs_review"]
    expected_topics: dict[str, Status] = Field(default_factory=dict)


class CaseScore(BaseModel):
    case_id: str
    verdict_correct: bool
    expected_verdict: str
    actual_verdict: str
    topics_total: int
    topics_correct: int
    flagged_for_human: int
    unverified_quotes: int
    cost_usd: float
    time_seconds: float


class Scorecard(BaseModel):
    total_cases: int
    verdicts_correct: int
    topics_total: int
    topics_correct: int
    total_flagged_for_human: int
    total_unverified_quotes: int
    total_cost_usd: float
    avg_time_seconds: float
    cases: list[CaseScore]

    @property
    def verdict_accuracy(self) -> float:
        return (self.verdicts_correct / self.total_cases) if self.total_cases else 0.0

    @property
    def topic_accuracy(self) -> float:
        return (self.topics_correct / self.topics_total) if self.topics_total else 0.0

    def to_markdown(self) -> str:
        lines = [
            "| Metric | Value |",
            "| --- | --- |",
            f"| Test cases | {self.total_cases} |",
            f"| Verdicts correct | {self.verdicts_correct}/{self.total_cases} ({self.verdict_accuracy:.0%}) |",
            f"| Requirement checks correct | {self.topics_correct}/{self.topics_total} ({self.topic_accuracy:.0%}) |",
            f"| Findings flagged for human | {self.total_flagged_for_human} |",
            f"| Unverified / fabricated quotes | {self.total_unverified_quotes} |",
            f"| Total cost (USD) | ${self.total_cost_usd:.4f} |",
            f"| Avg time per run (s) | {self.avg_time_seconds:.2f}s |",
        ]
        return "\n".join(lines)


def _norm_topic(topic: str) -> str:
    return topic.strip().lower().replace("-", "_").replace(" ", "_")


def _words(topic: str) -> frozenset[str]:
    """Topic words, singular: 'Applicable Standards' -> {'applicable', 'standard'}."""
    words = (w for w in re.split(r"[^a-z0-9]+", topic.lower()) if w)
    return frozenset(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words)


def _matching(expected_topic: str, findings: list[Finding]) -> list[Finding]:
    """The findings about an expected topic: those with the same topic words if any, else every finding
    whose topic words contain the expected ones or are contained in them ('standards' -> 'ul_standard'
    and 'ansi_standard'). Whole words only, so 'bus' never matches 'busway' or 'bus_material' a 'bus_ampacity'."""
    want = _words(expected_topic)
    same = [f for f in findings if _words(f.topic) == want]
    return same or [f for f in findings if (got := _words(f.topic)) and (want <= got or got <= want)]


def score_output(output: AgentOutput[Result], case: EvalCase) -> CaseScore:
    """Compare one AgentOutput against an EvalCase's ground truth."""
    topics_correct = 0
    for expected_topic, expected_status in case.expected_topics.items():
        # Every finding about the topic must have the expected status, so a split topic
        # ("ul_standard" complies, "ansi_standard" unclear) isn't counted as right.
        found = _matching(expected_topic, output.findings)
        if found and all(f.status == expected_status for f in found):
            topics_correct += 1

    unverified = sum(
        1
        for f in output.findings
        for ev in f.evidence
        if not ev.verified
    )
    flagged = sum(1 for f in output.findings if f.needs_human)

    return CaseScore(
        case_id=case.case_id,
        verdict_correct=(output.result.verdict == case.expected_verdict),
        expected_verdict=case.expected_verdict,
        actual_verdict=output.result.verdict,
        topics_total=len(case.expected_topics),
        topics_correct=topics_correct,
        flagged_for_human=flagged,
        unverified_quotes=unverified,
        cost_usd=output.cost_usd,
        time_seconds=output.time_seconds,
    )


def summarize_scores(case_scores: list[CaseScore]) -> Scorecard:
    total = len(case_scores)
    return Scorecard(
        total_cases=total,
        verdicts_correct=sum(c.verdict_correct for c in case_scores),
        topics_total=sum(c.topics_total for c in case_scores),
        topics_correct=sum(c.topics_correct for c in case_scores),
        total_flagged_for_human=sum(c.flagged_for_human for c in case_scores),
        total_unverified_quotes=sum(c.unverified_quotes for c in case_scores),
        total_cost_usd=round(sum(c.cost_usd for c in case_scores), 4),
        avg_time_seconds=round(sum(c.time_seconds for c in case_scores) / total, 2) if total else 0.0,
        cases=case_scores,
    )


def run_eval(cases_path: str | Path) -> Scorecard:
    raw = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(item) for item in raw]
    scores = [score_output(run(case.input), case) for case in cases]
    return summarize_scores(scores)


if __name__ == "__main__":
    scorecard = run_eval(sys.argv[1])
    print(scorecard.to_markdown())
    print("\nDetails JSON:")
    print(scorecard.model_dump_json(indent=2))
