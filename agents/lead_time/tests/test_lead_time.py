"""Unit and integration tests for Lead-Time Predictor (Expert 6).

Covers clean cases (must NOT over-flag), thin-evidence widening, optimistic-quote
traps, vendor overrun history, drawing-approval clock, unverified quotes, and
downstream handoff to Delivery Risk & Product Discovery.

Run: .venv/bin/python -m unittest discover -s agents/lead_time/tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path

from agents.lead_time.agent import Input, ItemRequest, run, to_lead_time_map


class LeadTimePredictorTests(unittest.TestCase):
    def test_clean_verified_quote_within_market_is_not_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            quote_file = Path(tmp) / "vendor_b_bid.txt"
            quote_file.write_text(
                "Vendor B Bid: Lead time is 36-46 weeks ARO (after receipt of order).\n",
                encoding="utf-8",
            )
            out = run(
                Input(
                    project_id="alpha",
                    as_of=date(2026, 12, 6),
                    order_date=date(2026, 12, 10),
                    items=[
                        ItemRequest(
                            item_id="SWGR-480V-01",
                            description="480V 2000A low-voltage switchgear",
                            vendor_id="V-B",
                            quoted_weeks_min=36,
                            quoted_weeks_max=46,
                            quote="Lead time is 36-46 weeks ARO (after receipt of order).",
                            quote_path=str(quote_file),
                        )
                    ],
                )
            )

        self.assertEqual(out.agent, "lead_time_predictor")
        self.assertEqual(out.cost_usd, 0.0)
        self.assertFalse(out.needs_human)  # Clean case must NOT be over-flagged!
        p = out.result.predictions[0]
        self.assertEqual(p.basis, "vendor_quote")
        self.assertEqual(p.quote_vs_market, "within")
        self.assertFalse(p.evidence_thin)
        self.assertEqual(p.p10_weeks, 36.0)
        self.assertEqual(p.p50_weeks, 41.0)
        self.assertEqual(p.p90_weeks, 46.0)
        self.assertFalse(p.counts_from_approval)
        self.assertEqual(
            [s.stage for s in p.stage_breakdown],
            ["drawing_approval", "fabrication", "factory_test", "transit"],
        )

    def test_market_only_thin_evidence_widens_p90_and_feeds_downstream(self) -> None:
        out = run(
            Input(
                project_id="alpha",
                as_of=date(2026, 12, 6),
                order_date=date(2026, 12, 10),
                items=[
                    ItemRequest(
                        item_id="SWGR-480V-01",
                        description="480V 2000A UL 1558 switchgear",
                        vendor_id="ABB",
                    )
                ],
            )
        )

        self.assertTrue(out.needs_human)
        p = out.result.predictions[0]
        self.assertEqual(p.basis, "market")
        self.assertTrue(p.evidence_thin)
        self.assertIsNotNone(p.p10_weeks)
        self.assertIsNotNone(p.p90_weeks)
        self.assertGreater(p.p90_weeks, p.weeks_high)
        self.assertEqual(len(p.stage_breakdown), 4)

        lt_map = to_lead_time_map(out)
        self.assertIn("ABB", lt_map)
        self.assertEqual(lt_map["ABB"], (p.p10_weeks, p.p90_weeks))

    def test_optimistic_quote_below_market_is_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            quote_file = Path(tmp) / "vendor_fast.txt"
            quote_file.write_text(
                "Vendor Fast promises delivery in 10-12 weeks from PO.\n",
                encoding="utf-8",
            )
            out = run(
                Input(
                    as_of=date(2026, 12, 6),
                    items=[
                        ItemRequest(
                            item_id="SWGR-480V-01",
                            vendor_id="V-FAST",
                            quoted_weeks_min=10,
                            quoted_weeks_max=12,
                            quote="Vendor Fast promises delivery in 10-12 weeks from PO.",
                            quote_path=str(quote_file),
                        )
                    ],
                )
            )

        self.assertTrue(out.needs_human)
        p = out.result.predictions[0]
        self.assertEqual(p.basis, "vendor_quote_below_market")
        self.assertEqual(p.quote_vs_market, "shorter")
        self.assertGreater(p.weeks_high, 12)

    def test_drawing_approval_clock_and_vendor_overrun_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            quote_file = Path(tmp) / "vendor_a_bid.txt"
            quote_file.write_text(
                "Delivery: 36-40 weeks after drawing approval.\n",
                encoding="utf-8",
            )
            hist_csv = Path(tmp) / "history.csv"
            hist_csv.write_text(
                "po_id,item_id,vendor_id,order_date,lead_time_weeks_min,lead_time_weeks_max,received_date\n"
                "PO-OLD-1,SWGR-480V-99,V-A,2024-01-01,30,40,2025-01-20\n",
                encoding="utf-8",
            )
            out = run(
                Input(
                    as_of=date(2026, 12, 6),
                    history_paths=[str(hist_csv)],
                    items=[
                        ItemRequest(
                            item_id="SWGR-480V-01",
                            vendor_id="V-A",
                            quoted_weeks_min=36,
                            quoted_weeks_max=40,
                            quote="Delivery: 36-40 weeks after drawing approval.",
                            quote_path=str(quote_file),
                        )
                    ],
                )
            )

        self.assertTrue(out.needs_human)
        p = out.result.predictions[0]
        self.assertTrue(p.counts_from_approval)
        self.assertEqual(p.basis, "vendor_quote_and_history")
        self.assertGreater(p.weeks_high, 40)
        self.assertGreater(p.p90_weeks, p.weeks_high)
        self.assertIsNotNone(p.history)
        self.assertEqual(p.history.late, 1)

    def test_unverified_quote_is_ignored_and_unknown_category_escalates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            quote_file = Path(tmp) / "empty.txt"
            quote_file.write_text("Nothing about lead time here.\n", encoding="utf-8")
            out = run(
                Input(
                    as_of=date(2026, 12, 6),
                    items=[
                        ItemRequest(
                            item_id="MYSTERY-WIDGET-99",
                            vendor_id="V-X",
                            quoted_weeks_min=10,
                            quoted_weeks_max=12,
                            quote="10-12 weeks guaranteed",
                            quote_path=str(quote_file),
                        )
                    ],
                )
            )

        self.assertTrue(out.needs_human)
        p = out.result.predictions[0]
        self.assertFalse(p.quote_checked)
        self.assertEqual(p.basis, "none")
        self.assertIsNone(p.weeks_high)


if __name__ == "__main__":
    unittest.main()
