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
        self.assertEqual(r.oa_price_change_usd, 6646.5)
        self.assertEqual(r.invoice_amount_in_question_usd, 9700.0)  # startup billed early + expediting + freight

        fields = {d.field for d in r.discrepancies}
        self.assertIn("model_number", fields)
        self.assertIn("total_price", fields)
        self.assertIn("surcharge", fields)
        self.assertIn("ship_date", fields)
        self.assertIn("lead_time_weeks", fields)
        self.assertIn("incoterms", fields)
        self.assertIn("warranty", fields)
        self.assertIn("payment_terms", fields)
        self.assertIn("unapproved_line:EXP-FEE-01", fields)
        self.assertIn("quantity:SVC-STARTUP", fields)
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


def _write(root: Path, **files: str) -> dict[str, str]:
    paths = {}
    for name, text in files.items():
        (root / f"{name}.txt").write_text(text, encoding="utf-8")
        paths[name] = str(root / f"{name}.txt")
    return paths


PO = ("Vendor: Acme Test Co\nPO Number: PO-9\nModel Number: M-1\nWarranty: 5 years parts and labor\n"
      "Lead Time: 20 weeks ARO\nPayment Terms: Net 30\n"
      "ITEM-1   Switchgear   2   $1,000.00   $2,000.00\nFreight: $0.00\nTax: $0.00\nTotal Price: $2,000.00\n")


class ReviewFixesTests(unittest.TestCase):
    """Cases added in review: silence is not acceptance, wrong documents, unreadable invoices."""

    def test_term_missing_from_acknowledgment_is_not_confirmed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp), po=PO, oa="Vendor: Acme Test Co\nPO Number: PO-9\nModel Number: M-1\n"
                       "Lead Time: 20 weeks ARO\nPayment Terms: Net 30\nTotal Price: $2,000.00\n")
            out = run(Input(po_path=p["po"], acknowledgment_path=p["oa"]))
        topics = {f.topic: f.status for f in out.findings}
        self.assertEqual(topics["oa_warranty"], "missing")
        self.assertEqual(out.result.verdict, "hold_for_review")
        self.assertTrue(out.needs_human)

    def test_same_warranty_in_other_words_is_not_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp), po=PO, oa=PO.replace("5 years parts and labor", "Five (5) years, parts & labor"))
            out = run(Input(po_path=p["po"], acknowledgment_path=p["oa"]))
        self.assertEqual({f.topic: f.status for f in out.findings}["oa_warranty"], "complies")
        self.assertEqual(out.result.verdict, "approved")

    def test_longer_lead_time_and_wrong_po_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            oa = PO.replace("20 weeks ARO", "24 weeks ARO").replace("PO Number: PO-9", "PO Number: PO-10")
            p = _write(Path(tmp), po=PO, oa=oa)
            out = run(Input(po_path=p["po"], acknowledgment_path=p["oa"]))
        fields = {d.field: d for d in out.result.discrepancies}
        self.assertEqual(fields["lead_time_weeks"].days_impact, 28)
        self.assertEqual(fields["po_number"].severity, "critical")
        self.assertEqual(out.result.verdict, "dispute")

    def test_invoice_from_another_supplier_is_disputed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inv = PO.replace("Vendor: Acme Test Co", "Vendor: Other Supplier LLC").replace("PO Number", "Invoice Number: I-1\nPO Number")
            p = _write(Path(tmp), po=PO, rc=PO, inv=inv)
            out = run(Input(po_path=p["po"], receipt_path=p["rc"], invoice_path=p["inv"]))
        self.assertEqual(out.result.payment_action, "dispute")
        self.assertIn("vendor", {d.field for d in out.result.discrepancies})

    def test_unreadable_invoice_is_held_never_approved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(Path(tmp), po=PO, rc=PO, inv="Invoice Number: I-1\nPO Number: PO-9\nPlease pay the amount agreed.\n")
            out = run(Input(po_path=p["po"], receipt_path=p["rc"], invoice_path=p["inv"]))
        self.assertEqual(out.result.payment_action, "hold_payment")
        self.assertTrue(out.needs_human)

    def test_billed_more_than_ordered_and_table_rows_are_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inv = ("Vendor: Acme Test Co\nInvoice Number: I-2\nPO Number: PO-9\n"
                   "ITEM-1   Switchgear   3   $1,000.00   $3,000.00\nTotal Price: $3,000.00\n")
            rc = PO.replace("ITEM-1   Switchgear   2", "ITEM-1   Switchgear   3").replace("$2,000.00\nFreight", "$3,000.00\nFreight")
            p = _write(Path(tmp), po=PO, rc=rc, inv=inv)
            out = run(Input(po_path=p["po"], receipt_path=p["rc"], invoice_path=p["inv"]))
        fields = {d.field for d in out.result.discrepancies}
        self.assertIn("quantity_vs_po:ITEM-1", fields)
        self.assertIn("over_shipment:ITEM-1", fields)
        self.assertEqual(out.result.payment_action, "dispute")

    def test_fixes_from_blind_test(self) -> None:
        """The blind test (data/post_award_eval/case_01) found these three; fixed after the run."""
        with tempfile.TemporaryDirectory() as tmp:
            po = PO.replace("Payment Terms: Net 30", "Payment Terms: Net 30\nIncoterms: FOB Origin").replace("Tax: $0.00\n", "")
            oa = po.replace("PO Number: PO-9", "Customer PO Number: PO-9").replace("FOB Origin", "F.O.B. origin")
            inv = po.replace("PO Number", "Invoice Number: I-3\nPO Number").replace(
                "Total Price: $2,000.00", "Tax: $100.00\nTotal Price: $2,100.00")
            p = _write(Path(tmp), po=po, oa=oa, rc=po, inv=inv)
            ack = run(Input(po_path=p["po"], acknowledgment_path=p["oa"]))
            bill = run(Input(po_path=p["po"], receipt_path=p["rc"], invoice_path=p["inv"]))
        self.assertEqual(ack.result.verdict, "approved")  # same PO number and same shipping terms
        self.assertIn("tax", {d.field for d in bill.result.discrepancies})  # tax on an invoice, none on the PO
        self.assertEqual(bill.result.payment_action, "hold_payment")

    def test_revision_drift_newly_failing_and_dropped(self) -> None:
        rev0 = {"findings": [{"topic": "warranty", "status": "deviates", "evidence": []}]}
        rev1 = {"findings": [{"topic": "enclosure", "status": "deviates", "evidence": []}]}
        out = run(Input(rev0_spec_output=rev0, rev1_spec_output=rev1))
        kinds = {c.topic: c.kind for c in out.result.revision_changes}
        self.assertEqual(kinds, {"warranty": "dropped", "enclosure": "newly_failing"})
        self.assertTrue(out.needs_human)


if __name__ == "__main__":
    unittest.main()
