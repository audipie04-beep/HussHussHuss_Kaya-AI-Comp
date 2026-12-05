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
