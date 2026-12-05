"""Unit and integration tests for Clarification Drafter (Expert 5).

Run: .venv/bin/python -m unittest discover -s agents/clarification_drafter/tests -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agents.clarification_drafter.agent import Input, run


class ClarificationDrafterTests(unittest.TestCase):
    def test_groups_by_vendor_prioritizes_blocking_and_cites_exact_quotes(self) -> None:
        spec_va = {
            "agent": "spec_compliance",
            "item_id": "SWGR-480V-01",
            "result": {
                "vendor_id": "V-A",
                "verdict": "fails",
                "contradictions": [
                    {
                        "contradiction_id": "C-001",
                        "topic": "warranty",
                        "claim_a": "5-year comprehensive warranty",
                        "claim_b": "3-year limited warranty",
                        "explanation": "Brochure and submittal disagree on warranty.",
                        "evidence_a": {
                            "doc_id": "BROCHURE",
                            "file": "brochure.pdf",
                            "page": 1,
                            "quote": "5-year comprehensive warranty",
                            "verified": True,
                        },
                        "evidence_b": {
                            "doc_id": "SUBMITTAL",
                            "file": "vendor_a.pdf",
                            "page": 2,
                            "quote": "3-year limited warranty",
                            "verified": True,
                        },
                        "verified": True,
                    }
                ],
            },
            "findings": [
                {
                    "finding_id": "F-001",
                    "topic": "enclosure_finish",
                    "status": "unclear",
                    "expected": "ANSI 61 powder coat",
                    "found": "gray finish",
                    "explanation": "Finish type unclear.",
                    "confidence": 0.6,
                    "needs_human": True,
                    "evidence": [
                        {
                            "doc_id": "SPEC-01",
                            "file": "spec.pdf",
                            "page": 1,
                            "quote": "ANSI 61 light gray powder coat finish.",
                            "verified": True,
                        }
                    ],
                },
                {
                    "finding_id": "F-002",
                    "topic": "seismic_qualification",
                    "status": "missing",
                    "expected": "IBC Seismic Design Category D",
                    "found": None,
                    "explanation": "Not mentioned in submittal.",
                    "confidence": 0.95,
                    "needs_human": False,
                    "evidence": [
                        {
                            "doc_id": "SPEC-01",
                            "file": "spec.pdf",
                            "page": 2,
                            "quote": "Certified to IBC Seismic Design Category D.",
                            "verified": True,
                        }
                    ],
                },
            ],
        }

        bid_out = {
            "agent": "bid_leveler",
            "item_id": "SWGR-480V-01",
            "result": {"recommended_vendor_id": "V-B"},
            "findings": [
                {
                    "finding_id": "F-010",
                    "vendor_id": "V-C",
                    "topic": "freight_inclusion",
                    "status": "unclear",
                    "expected": "FOB Job Site freight included",
                    "found": "Freight TBD at shipment",
                    "explanation": "Freight cost not stated.",
                    "confidence": 0.5,
                    "needs_human": True,
                    "evidence": [
                        {
                            "doc_id": "BID-VC",
                            "file": "bid_vendor_c.pdf",
                            "page": 1,
                            "quote": "Freight TBD at shipment",
                            "verified": True,
                        }
                    ],
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "spec_va.json"
            bp = Path(tmp) / "bid.json"
            sp.write_text(json.dumps(spec_va), encoding="utf-8")
            bp.write_text(json.dumps(bid_out), encoding="utf-8")

            out = run(
                Input(
                    project_id="alpha",
                    item_id="SWGR-480V-01",
                    project_name="Project Alpha",
                    buyer_name="Kasak — Procurement",
                    response_due_date="2026-12-10",
                    spec_output_paths=[str(sp)],
                    bid_output_paths=[str(bp)],
                )
            )

        self.assertEqual(out.agent, "clarification_drafter")
        self.assertTrue(out.needs_human)
        self.assertEqual(out.result.vendors_contacted, 2)
        self.assertEqual(len(out.result.emails), 2)
        self.assertEqual(len(out.result.questions), 4)

        # Blocking questions come before minor ones.
        self.assertEqual(out.result.questions[0].priority, "blocking")
        self.assertEqual(out.result.questions[-1].topic, "enclosure_finish")

        email_va = next(e for e in out.result.emails if e.vendor_id == "V-A")
        self.assertTrue(email_va.requires_human_approval)
        self.assertIn("Action Required", email_va.subject)
        self.assertIn("brochure.pdf, p.1", email_va.body)
        self.assertIn("vendor_a.pdf, p.2", email_va.body)
        self.assertIn("2026-12-10", email_va.body)

        email_vc = next(e for e in out.result.emails if e.vendor_id == "V-C")
        self.assertIn("bid_vendor_c.pdf, p.1", email_vc.body)
        self.assertIn("Freight TBD at shipment", email_vc.body)

    def test_no_gaps_produces_zero_emails(self) -> None:
        clean_spec = {
            "agent": "spec_compliance",
            "result": {"vendor_id": "V-B", "verdict": "passes", "contradictions": []},
            "findings": [
                {
                    "finding_id": "F-001",
                    "topic": "voltage",
                    "status": "complies",
                    "expected": "480V",
                    "found": "480V",
                    "explanation": "Complies.",
                    "confidence": 0.99,
                    "needs_human": False,
                    "evidence": [],
                }
            ],
        }
        out = run(Input(spec_outputs=[clean_spec]))
        self.assertEqual(out.result.vendors_contacted, 0)
        self.assertEqual(out.result.emails, [])
        self.assertEqual(out.result.questions, [])


if __name__ == "__main__":
    unittest.main()


# ---- the real formats of the bid leveler and delivery risk outputs ----
def _ev(doc_id, file, quote, verified=True):
    return {"doc_id": doc_id, "file": file, "page": 1, "quote": quote, "verified": verified}


def _leveler(questions=None):
    out = {
        "agent": "bid_leveler",
        "result": {"recommended_vendor_id": "V-C"},
        "findings": [
            {"topic": "V-A/training", "status": "missing", "explanation": "Not mentioned.", "evidence": []},
            {"topic": "recommendation", "status": "unclear", "explanation": "Close call.", "evidence": []},
            {"topic": "V-B/offloading", "status": "deviates", "explanation": "Excluded.",
             "evidence": [_ev("BID-V-B-R0", "vendor_b.txt", "Offloading is not included.")]},
        ],
    }
    if questions is not None:
        out["result"]["questions"] = questions
    return out


SPEC_VC = {
    "agent": "spec_compliance",
    "result": {"vendor_id": "V-C", "verdict": "needs_review",
               "gaps": [{"topic": "warranty", "question": "Please confirm your warranty."}]},
    "findings": [
        {"topic": "warranty", "status": "missing", "expected": "5-year warranty", "explanation": "Not stated.",
         "evidence": [_ev("spec", "spec.pdf", "Minimum 5-year warranty.")]},
        {"topic": "metering", "status": "unclear", "expected": "native Modbus", "found": "optional module",
         "explanation": "Optional.", "evidence": [_ev("vendor_c", "vendor_c.pdf", "made up quote", verified=False)]},
    ],
}


class RealFormats(unittest.TestCase):
    def test_leveler_findings_go_to_their_own_vendor_and_internal_topics_are_skipped(self) -> None:
        out = run(Input(bid_outputs=[_leveler()]))
        asked = {(q.vendor_id, q.topic) for q in out.result.questions}
        self.assertEqual(asked, {("V-A", "training")})  # not sent to the recommended V-C; "recommendation" skipped

    def test_uses_the_leveler_questions_without_repeating_the_spec_ones(self) -> None:
        leveler = _leveler([{"vendor_id": "V-B", "affects_recommendation": True,
                             "questions": ["Your bid excludes offloading, rigging and setting in place. What would it cost to add it?"]},
                            {"vendor_id": "V-C", "affects_recommendation": True,
                             "questions": ["What is your lead time after approval of drawings?", "Please confirm your warranty."]}])
        out = run(Input(spec_outputs=[SPEC_VC], bid_outputs=[leveler]))
        by = {(q.vendor_id, q.source_agent, q.topic): q for q in out.result.questions}
        self.assertEqual(by[("V-B", "bid_leveler", "offloading")].status, "unpriced")
        self.assertEqual(by[("V-B", "bid_leveler", "offloading")].citations[0].file, "vendor_b.txt")
        self.assertIn(("V-C", "bid_leveler", "lead_time"), by)
        leveler2 = _leveler([{"vendor_id": "V-C", "affects_recommendation": False, "questions": [
            "Does your price include spare parts or spare fuses? Your bid doesn't mention it. If not, what would it cost to add?"]}])
        spare = run(Input(bid_outputs=[leveler2])).result.questions
        self.assertEqual([(q.topic, q.status) for q in spare if q.vendor_id == "V-C"], [("spare_parts", "missing")])
        texts = [q.question for q in out.result.questions]
        self.assertEqual(texts.count("Please confirm your warranty."), 1)  # the spec agent's question, asked once
        self.assertEqual(by[("V-C", "spec_compliance", "warranty")].question, "Please confirm your warranty.")

    def test_unverified_quotes_are_never_cited(self) -> None:
        out = run(Input(spec_outputs=[SPEC_VC]))
        q = next(q for q in out.result.questions if q.topic == "metering")
        self.assertEqual(q.citations, [])
        self.assertNotIn("made up quote", out.result.emails[0].body)

    def test_spec_deviations_ask_for_a_compliant_option(self) -> None:
        spec = {"result": {"vendor_id": "V-A", "verdict": "fails"},
                "findings": [{"topic": "main_bus_material", "status": "deviates", "expected": "copper", "found": "aluminum",
                              "explanation": "Aluminum.", "evidence": [_ev("vendor_a", "vendor_a.pdf", "Aluminum bus.")]}]}
        q = run(Input(spec_outputs=[spec])).result.questions[0]
        self.assertEqual((q.status, q.priority), ("deviates", "blocking"))
        self.assertIn("compliant option", q.question)

    def test_late_bids_get_a_schedule_question(self) -> None:
        delivery = {"agent": "delivery_risk", "result": {"bids": [
            {"vendor_id": "V-C", "need_by": "2027-03-01", "arrival_earliest": "2027-06-19", "arrival_latest": "2027-07-03",
             "days_late": 124, "risk": "high"},
            {"vendor_id": "V-B", "need_by": "2027-08-01", "arrival_earliest": "2027-07-03", "arrival_latest": "2027-07-17",
             "days_late": -15, "risk": "low"}]},
            "findings": [{"topic": "V-C/delivery", "status": "deviates", "found": "arrives 2027-06-19 to 2027-07-03 if ordered 2026-12-05",
                          "evidence": [_ev("BID-V-C", "vendor_c.txt", "Lead time: 28 to 30 weeks."), _ev("SCHEDULE", "schedule.csv", "X,2027-03-01")]}]}
        out = run(Input(delivery_outputs=[delivery]))
        self.assertEqual([q.vendor_id for q in out.result.questions], ["V-C"])  # V-B arrives in time
        q = out.result.questions[0]
        self.assertEqual((q.priority, q.blocks, q.status), ("blocking", "schedule_confirmation", "late"))
        self.assertIn("124 days", q.question)
        self.assertEqual([c.file for c in q.citations], ["vendor_c.txt"])  # our schedule file isn't cited to the vendor

    def test_short_keywords_match_whole_words(self) -> None:
        from agents.clarification_drafter.agent import _priority_and_blocks
        self.assertEqual(_priority_and_blocks("ul_standard", "spec_compliance")[0], "blocking")
        self.assertEqual(_priority_and_blocks("modular_frame", "spec_compliance")[0], "minor")  # not "ul"
