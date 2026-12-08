"""Unit and integration tests for Vendor Trust Scorecard (Expert 9).

Covers trusted vendor (no over-flagging), high-risk late/price-creeping vendor
with Bid Leveler cross-check warning, thin-history escalation, and non-ISO dates.

Run: .venv/bin/python -m unittest discover -s agents/vendor_scorecard/tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agents.vendor_scorecard.agent import Input, run


class VendorScorecardTests(unittest.TestCase):
    def test_trusted_vendor_alone_is_not_overflagged(self) -> None:
        out = run(
            Input(
                history_path="data/vendor_history/past_orders.csv",
                vendor_ids=["V-B"],
                recommended_vendor_id="V-B",
            )
        )
        self.assertEqual(out.agent, "vendor_scorecard")
        self.assertEqual(out.cost_usd, 0.0)
        self.assertFalse(out.needs_human)  # Clean trusted vendor must NOT over-flag!
        v = out.result.vendors[0]
        self.assertEqual(v.tier, "trusted")
        self.assertEqual(v.on_time_rate_pct, 100.0)
        self.assertEqual(v.avg_price_creep_pct, 0.0)
        self.assertEqual(v.trust_score, 100.0)
        self.assertIsNone(out.result.cross_check_warning)
        self.assertTrue(all(ev.verified for f in out.findings for ev in f.evidence))

    def test_high_risk_vendor_triggers_bid_leveler_cross_check_warning(self) -> None:
        out = run(
            Input(
                history_path="data/vendor_history/past_orders.csv",
                recommended_vendor_id="V-A",
            )
        )
        self.assertTrue(out.needs_human)
        by_id = {v.vendor_id: v for v in out.result.vendors}
        self.assertEqual(by_id["V-B"].tier, "trusted")
        self.assertEqual(by_id["V-A"].tier, "high_risk")
        self.assertEqual(by_id["V-A"].late_orders, 3)
        self.assertGreater(by_id["V-A"].avg_days_late, 30.0)
        self.assertGreater(by_id["V-A"].avg_price_creep_pct, 5.0)
        self.assertEqual(by_id["V-NEW"].tier, "insufficient_history")
        self.assertEqual(out.result.recommended_vendor_tier, "high_risk")
        self.assertIn("V-A", out.result.cross_check_warning or "")
        # Ranking order: V-B (trusted) comes first!
        self.assertEqual(out.result.vendors[0].vendor_id, "V-B")
        self.assertTrue(all(ev.verified for f in out.findings for ev in f.evidence))

    def test_ambiguous_date_in_history_csv_flagged_never_guessed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_dates.csv"
            p.write_text(
                "po_id,item_id,vendor_id,promised_date,actual_delivery_date,po_price_usd,final_invoiced_usd,spec_issues\n"
                "PO-1,SWGR-01,V-Z,01-03-2025,2025-04-01,100000,100000,0\n",
                encoding="utf-8",
            )
            out = run(Input(history_path=str(p)))
        self.assertTrue(out.needs_human)
        topics = {f.topic: f.status for f in out.findings}
        self.assertEqual(topics["vendor_history_date_V-Z_PO-1"], "unclear")

    def test_open_overdue_order_counts_as_late_with_as_of(self) -> None:
        out = run(Input(history_path="data/vendor_history/past_orders.csv", vendor_ids=["V-A"], as_of="2026-12-06"))
        v = out.result.vendors[0]
        self.assertEqual(v.open_overdue_orders, 1)  # PO-2026-031, promised 2026-11-02, not delivered
        self.assertEqual(v.late_orders, 4)
        self.assertEqual(v.worst_days_late, 44)

    def test_approved_changes_are_not_price_creep(self) -> None:
        out = run(Input(history_path="data/vendor_history/past_orders.csv", vendor_ids=["V-C"]))
        v = out.result.vendors[0]
        # 5,520 + 2,700 billed above PO, of which 2,760 was an approved change
        self.assertEqual(v.total_price_creep_usd, 5460.0)

    def test_recommended_vendor_without_history_is_warned(self) -> None:
        out = run(Input(history_path="data/vendor_history/past_orders.csv", recommended_vendor_id="V-Q"))
        self.assertEqual(out.result.recommended_vendor_tier, "insufficient_history")
        self.assertIn("no past orders", out.result.cross_check_warning or "")
        self.assertTrue(out.needs_human)


if __name__ == "__main__":
    unittest.main()
