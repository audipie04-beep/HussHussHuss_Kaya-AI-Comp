"""Unit and integration tests for Post-Award & Sneaky-Seller Auditor (Expert 8).

Covers clean cases (must NOT over-flag), sneaky Order Acknowledgments, 3-way
Invoice mismatches, duplicate invoices, decoy totals, ambiguous Excel dates,
and submittal Revision Drift (resolved / still_failing / regressed).

Run: .venv/bin/python -m unittest discover -s agents/post_award_auditor/tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agents.post_award_auditor.agent import Input, run


class PostAwardAuditorTests(unittest.TestCase):
    def test_clean_po_oa_and_invoice_approves_without_human_handoff(self) -> None:
        out = run(
            Input(
                vendor_id="V-B",
                po_path="data/post_award/clean/po.txt",
                acknowledgment_path="data/post_award/clean/oa.txt",
                receipt_path="data/post_award/clean/receipt.txt",
                invoice_path="data/post_award/clean/invoice.txt",
            )
        )
        self.assertEqual(out.agent, "post_award_auditor")
        self.assertEqual(out.cost_usd, 0.0)
        self.assertEqual(out.result.verdict, "approved")
        self.assertEqual(out.result.payment_action, "approve_payment")
        self.assertEqual(out.result.dollar_variance_usd, 0.0)
        self.assertEqual(out.result.ship_slip_days, 0)
        self.assertFalse(out.needs_human)  # Clean case must NOT over-flag!
        self.assertTrue(all(ev.verified for f in out.findings for ev in f.evidence))

    def test_sneaky_oa_and_short_ship_invoice_caught_with_verified_quotes(self) -> None:
        out = run(
            Input(
                vendor_id="V-A",
                po_path="data/post_award/clean/po.txt",
                acknowledgment_path="data/post_award/sneaky/oa.txt",
                receipt_path="data/post_award/sneaky/receipt.txt",
                invoice_path="data/post_award/sneaky/invoice.txt",
            )
        )
        r = out.result
        self.assertEqual(r.verdict, "dispute")
        self.assertEqual(r.payment_action, "dispute")
        self.assertTrue(out.needs_human)
        self.assertEqual(r.ship_slip_days, 42)
        self.assertGreater(r.dollar_variance_usd, 75000.0)

        fields = {d.field for d in r.discrepancies}
        self.assertIn("model_number", fields)
        self.assertIn("total_price", fields)
        self.assertIn("surcharge", fields)
        self.assertIn("ship_date", fields)
        self.assertIn("lead_time_clock", fields)
        self.assertIn("incoterms", fields)
        self.assertIn("warranty", fields)
        self.assertIn("payment_terms", fields)
        self.assertIn("unapproved_line:EXP-FEE-01", fields)
        self.assertIn("quantity:SWGR-480V-01", fields)
        self.assertIn("freight", fields)
        self.assertTrue(all(ev.verified for f in out.findings for ev in f.evidence))

    def test_duplicate_invoice_decoy_total_and_ambiguous_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            po = root / "po.txt"
            oa = root / "oa.txt"
            rc = root / "rc.txt"
            inv = root / "inv.txt"

            po.write_text(
                "PO Number: PO-1\nShip Date: 2027-03-01\n"
                "LINE: ITEM-1 | Switchgear | qty=1 | unit=$10,000.00 | total=$10,000.00\n"
                "Total Price: $10,000.00\n",
                encoding="utf-8",
            )
            oa.write_text(
                "PO Number: PO-1\nShip Date: 01-03-2027\nTotal Price: $10,000.00\n",
                encoding="utf-8",
            )
            rc.write_text(
                "PO Number: PO-1\n"
                "LINE: ITEM-1 | Switchgear | qty=1 | unit=$10,000.00 | total=$10,000.00\n",
                encoding="utf-8",
            )
            inv.write_text(
                "Invoice Number: INV-DUP-99\nPO Number: PO-1\n"
                "LINE: ITEM-1 | Switchgear | qty=1 | unit=$10,000.00 | total=$10,000.00\n"
                "Total Price: $12,500.00\n",
                encoding="utf-8",
            )

            out = run(
                Input(
                    vendor_id="V-X",
                    po_path=str(po),
                    acknowledgment_path=str(oa),
                    receipt_path=str(rc),
                    invoice_path=str(inv),
                    paid_invoice_ids=["INV-DUP-99"],
                )
            )

        self.assertEqual(out.result.verdict, "dispute")
        self.assertTrue(out.needs_human)
        topics = {f.topic: f.status for f in out.findings}
        self.assertEqual(topics["oa_ship_date"], "unclear")  # Ambiguous 01-03-2027 never guessed!
        self.assertEqual(topics["invoice_duplicate_check"], "deviates")
        self.assertEqual(topics["invoice_grand_total_math"], "deviates")

    def test_revision_drift_detects_resolved_still_failing_and_regressed(self) -> None:
        rev0 = {
            "findings": [
                {"topic": "main_bus_material", "status": "deviates", "evidence": []},
                {"topic": "warranty", "status": "deviates", "evidence": []},
                {"topic": "short_circuit_rating", "status": "complies", "evidence": []},
            ]
        }
        rev1 = {
            "findings": [
                {"topic": "main_bus_material", "status": "complies", "evidence": []},  # resolved!
                {"topic": "warranty", "status": "deviates", "evidence": []},  # still failing!
                {"topic": "short_circuit_rating", "status": "deviates", "evidence": []},  # REGRESSED!
            ]
        }

        out = run(Input(vendor_id="V-A", rev0_spec_output=rev0, rev1_spec_output=rev1))
        r = out.result
        self.assertEqual(r.verdict, "dispute")
        self.assertTrue(out.needs_human)
        self.assertEqual(r.resolved_count, 1)
        self.assertEqual(r.still_failing_count, 1)
        self.assertEqual(r.regressed_count, 1)
        by_topic = {c.topic: c.kind for c in r.revision_changes}
        self.assertEqual(by_topic["main_bus_material"], "resolved")
        self.assertEqual(by_topic["warranty"], "still_failing")
        self.assertEqual(by_topic["short_circuit_rating"], "regressed")


if __name__ == "__main__":
    unittest.main()
