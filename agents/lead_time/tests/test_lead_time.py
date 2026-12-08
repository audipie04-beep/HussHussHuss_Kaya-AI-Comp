"""Tests for the Lead Time Predictor, each against a hand-worked answer.

The tests use their own small market table (written below, test-only figures with example links), so
they don't change when the real table in data/lead_times/market.csv is updated.

Run: python -m pytest -q agents/lead_time
"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from agents.lead_time.agent import Input, ItemRequest, _percentiles, run, to_lead_time_map

HEADER = "row_id,category,subtype,weeks_low,weeks_high,figure_kind,period,published,publisher,cites,title,url,quote,region,checked_on"


def _row(rid, cat, low, high, published, publisher, quote, subtype="", cites="", url=None):
    url = url or f"https://example.org/{rid.lower()}"
    return f'{rid},{cat},{subtype},{low},{high},range,,{published},{publisher},{cites},t,{url},"{quote}",US,2026-12-06'


# Switchgear LV: three sources, recent. Medians: low 30, high 50.
SWGR = [
    _row("S1", "switchgear_lv", 20, 40, "2026-06", "Pub A", "LV switchgear 20 to 40 weeks"),
    _row("S2", "switchgear_lv", 30, 50, "2026-03", "Pub B", "LV switchgear 30 to 50 weeks"),
    _row("S3", "switchgear_lv", 40, 60, "2025-11", "Pub C", "LV switchgear 40 to 60 weeks"),
]


class LeadTimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _market(self, rows) -> str:
        path = self.dir / "market.csv"
        path.write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
        return str(path)

    def _bid(self, text: str) -> str:
        path = self.dir / "bid.txt"
        path.write_text(text + "\n", encoding="utf-8")
        return str(path)

    def _run(self, rows=SWGR, **kw):
        kw.setdefault("as_of", date(2026, 12, 6))
        return run(Input(market_path=self._market(rows), stages_path=str(self.dir / "none.csv"), **kw))

    # --- percentiles ---

    def test_percentiles_of_an_equal_mix_of_ranges(self) -> None:
        # One range 0-10: P10 = 1, P50 = 5, P90 = 9.
        self.assertEqual(_percentiles([(0, 10)]), (1.0, 5.0, 9.0))
        # 0-10 and 20-30 equally: half the weight below 10, so P50 sits at 10 (the gap); P10 = 2, P90 = 28.
        self.assertEqual(_percentiles([(0, 10), (20, 30)]), (2.0, 10.0, 28.0))
        # "Up to 50" counts as the single value 50.
        self.assertEqual(_percentiles([(None, 50)]), (50.0, 50.0, 50.0))
        # A spread for unseen sources widens P10 and P90 but keeps P50, the median of the plain mix.
        p10, p50, p90 = _percentiles([(30, 50)], 0.39)
        self.assertEqual(p50, 40.0)
        self.assertLess(p10, 32.0)  # the plain mix: 32
        self.assertGreater(p90, 48.0)  # the plain mix: 48
        self.assertEqual(_percentiles([(50, 50)], 0.39)[1], 50.0)
        self.assertLess(_percentiles([(50, 50)], 0.39)[0], 50.0)  # a single figure gets a range too

    def test_market_only_estimate_uses_source_medians_and_goes_to_a_person(self) -> None:
        out = self._run(items=[ItemRequest(item_id="SWGR-480V-01", vendor_id="ABB")], order_date=date(2027, 1, 4))
        p = out.result.predictions[0]
        self.assertEqual((p.basis, p.category), ("market", "switchgear_lv"))
        self.assertEqual(p.market_typical, (30.0, 50.0))  # median of lows, median of highs
        self.assertEqual(p.market_spread, (20.0, 60.0))
        # The plain mix of 20-40, 30-50, 40-60 gives 26 / 40 / 54 (below 26 is 0.3/3 = 0.1); the calibrated
        # spread for unseen sources widens P10 and P90 and keeps P50.
        self.assertEqual(_percentiles([(20, 40), (30, 50), (40, 60)]), (26.0, 40.0, 54.0))
        self.assertEqual(p.p50_weeks, 40.0)
        self.assertLess(p.p10_weeks, 26.0)
        self.assertGreater(p.p90_weeks, 54.0)
        self.assertEqual((p.weeks_low, p.weeks_high), (p.p10_weeks, p.p90_weeks))  # plan for P10-P90
        self.assertIn("Equal mix of the 3 source range(s)", p.percentile_method)
        self.assertEqual(p.arrival_earliest, date(2027, 1, 4) + timedelta(days=round(p.p10_weeks * 7)))
        self.assertEqual(p.stage_breakdown, [])  # no sourced stage data
        self.assertEqual((out.findings[0].status, out.findings[0].needs_human), ("unclear", True))
        self.assertEqual([e.doc_id for e in out.findings[0].evidence], ["MARKET-S1", "MARKET-S2", "MARKET-S3"])
        self.assertTrue(all(e.verified for e in out.findings[0].evidence))
        self.assertEqual(to_lead_time_map(out)["ABB"], (p.p10_weeks, p.p90_weeks))

    def test_pages_repeating_one_source_count_once(self) -> None:
        rows = SWGR + [_row("S4", "switchgear_lv", 90, 100, "2026-05", "Pub D", "LV switchgear 90 to 100 weeks",
                            cites="Pub C"),
                       _row("S5", "switchgear_lv", 90, 100, "2026-05", "Pub E", "LV switchgear 90-100 weeks",
                            cites="pub c")]
        p = self._run(rows, items=[ItemRequest(item_id="SWGR-480V-01")]).result.predictions[0]
        self.assertEqual(p.market_sources, 3)  # Pub C and the two pages citing it are one source: 40-100
        self.assertEqual(p.market_typical, (30.0, 50.0))

    def test_old_figures_are_used_only_when_newer_ones_are_too_few(self) -> None:
        rows = SWGR + [_row("OLD", "switchgear_lv", 100, 120, "2023-01", "Pub Old", "LV switchgear 100 to 120 weeks")]
        p = self._run(rows, items=[ItemRequest(item_id="SWGR-480V-01")]).result.predictions[0]
        self.assertNotIn("OLD", [s.row_id for s in p.sources])
        only_old = self._run([rows[-1]], items=[ItemRequest(item_id="SWGR-480V-01")]).result.predictions[0]
        self.assertEqual(only_old.market_typical, (100.0, 120.0))
        self.assertTrue(any("older figures were used" in d for d in only_old.drivers))
        self.assertLessEqual(only_old.confidence, 0.3)

    def test_a_figure_published_after_as_of_is_ignored(self) -> None:
        p = self._run(items=[ItemRequest(item_id="SWGR-480V-01")], as_of=date(2026, 4, 1)).result.predictions[0]
        self.assertEqual([s.row_id for s in p.sources], ["S2", "S3"])

    def test_unspecified_class_fills_in_when_a_category_is_thin(self) -> None:
        rows = [SWGR[0], _row("U1", "switchgear_unspecified", 50, 70, "2026-01", "Pub U", "switchgear 50 to 70 weeks")]
        p = self._run(rows, items=[ItemRequest(item_id="SWGR-480V-01")]).result.predictions[0]
        self.assertEqual(p.market_categories, ["switchgear_lv", "switchgear_unspecified"])
        self.assertEqual(p.market_sources, 2)

    def test_figures_for_a_similar_size_are_preferred(self) -> None:
        rows = [_row("T1", "transformer_distribution", 20, 30, "2026-01", "P1", "2,000 kVA 20 to 30 weeks", "2000 kVA"),
                _row("T2", "transformer_distribution", 24, 34, "2026-02", "P2", "2,500 kVA 24 to 34 weeks", "2500 kVA"),
                _row("T3", "transformer_distribution", 80, 100, "2026-03", "P3", "75 kVA 80 to 100 weeks", "75 kVA")]
        p = self._run(rows, items=[ItemRequest(item_id="XFMR-2000KVA-01")]).result.predictions[0]
        self.assertEqual(p.category, "transformer_distribution")
        self.assertEqual([s.row_id for s in p.sources], ["T2", "T1"])

    # --- vendor quotes ---

    def test_checked_quote_within_the_market_is_used_without_a_person(self) -> None:
        bid = self._bid("Lead time is 36-46 weeks ARO (after receipt of order).")
        out = self._run(items=[ItemRequest(item_id="SWGR-480V-01", vendor_id="V-B", quoted_weeks_min=36,
                                           quoted_weeks_max=46, quote="Lead time is 36-46 weeks ARO",
                                           quote_path=bid)], order_date=date(2026, 12, 10))
        p = out.result.predictions[0]
        self.assertEqual((p.basis, p.quote_vs_market, p.quote_checked), ("vendor_quote", "within", True))
        self.assertEqual((p.p10_weeks, p.p50_weeks, p.p90_weeks), (37.0, 41.0, 45.0))
        self.assertFalse(p.counts_from_approval)
        self.assertFalse(out.needs_human)
        self.assertEqual(out.findings[0].status, "complies")

    def test_quote_shorter_than_the_market_plans_for_the_market(self) -> None:
        bid = self._bid("Delivery in 10-12 weeks from PO.")
        out = self._run(items=[ItemRequest(item_id="SWGR-480V-01", vendor_id="V-FAST", quoted_weeks_min=10,
                                           quoted_weeks_max=12, quote="Delivery in 10-12 weeks from PO.",
                                           quote_path=bid)])
        p = out.result.predictions[0]
        self.assertEqual((p.basis, p.quote_vs_market), ("vendor_quote_below_market", "shorter"))
        self.assertEqual((p.weeks_low, p.weeks_high), (10, 50.0))
        self.assertEqual((out.findings[0].status, out.findings[0].needs_human), ("deviates", True))

    def test_quote_not_in_its_document_is_not_used(self) -> None:
        bid = self._bid("Nothing about lead time here.")
        out = self._run(items=[ItemRequest(item_id="WIDGET-99", vendor_id="V-X", quoted_weeks_min=10,
                                           quoted_weeks_max=12, quote="10-12 weeks guaranteed", quote_path=bid)])
        p = out.result.predictions[0]
        self.assertEqual((p.quote_checked, p.basis, p.weeks_high, p.category), (False, "none", None, None))
        self.assertEqual((out.findings[0].status, out.findings[0].needs_human), ("missing", True))

    def test_late_vendor_record_raises_the_high_end(self) -> None:
        bid = self._bid("Delivery: 36-40 weeks after drawing approval.")
        hist = self.dir / "history.csv"
        # Quoted max 40 weeks (280 days); it took 385 days (55 weeks): 1.375x the quote.
        hist.write_text("po_id,item_id,vendor_id,order_date,lead_time_weeks_min,lead_time_weeks_max,received_date\n"
                        "PO-OLD-1,SWGR-480V-99,V-A,2024-01-01,30,40,2025-01-20\n", encoding="utf-8")
        out = self._run(history_paths=[str(hist)], items=[ItemRequest(
            item_id="SWGR-480V-01", vendor_id="V-A", quoted_weeks_min=36, quoted_weeks_max=40,
            quote="Delivery: 36-40 weeks after drawing approval.", quote_path=bid)])
        p = out.result.predictions[0]
        self.assertTrue(p.counts_from_approval)
        self.assertEqual(p.basis, "vendor_quote_and_history")
        self.assertEqual(p.weeks_high, 55.0)  # 40 x 1.375
        self.assertEqual((p.history.late, p.history.worst_overrun), (1, 1.375))
        self.assertEqual(out.findings[0].status, "deviates")

    def test_bids_from_the_bid_leveler(self) -> None:
        bid = self.dir / "vendor_a.txt"
        bid.write_text("Lead time: 26 to 28 weeks after approval of drawings.\n", encoding="utf-8")
        payload = {"item_id": "SWGR-480V-01", "result": {"bids": [
            {"vendor_id": "V-A", "lead_time_weeks_min": 26, "lead_time_weeks_max": 28, "file": "vendor_a.txt"}]},
            "findings": [{"topic": "V-A/lead_time", "status": "complies", "evidence": [
                {"doc_id": "BID-V-A", "file": "vendor_a.txt", "page": 1, "verified": True,
                 "quote": "Lead time: 26 to 28 weeks after approval of drawings."}]}]}
        path = self.dir / "leveler.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        p = self._run(bid_leveler_output_paths=[str(path)]).result.predictions[0]
        self.assertEqual((p.vendor_id, p.quoted_weeks, p.counts_from_approval), ("V-A", (26, 28), True))
        self.assertEqual(p.quote_vs_market, "shorter")  # 28 < the market's typical shortest, 30

    # --- inputs ---

    def test_open_orders_and_schedule_items(self) -> None:
        orders = self.dir / "orders.csv"
        orders.write_text("po_id,item_id,vendor_id,order_date,lead_time_weeks_min,lead_time_weeks_max\n"
                          "PO-1,SWGR-480V-01,V-A,2026-12-01,35,45\nPO-2,CHILLER-01,V-D,2026-12-10,TBD,\n",
                          encoding="utf-8")
        schedule = self.dir / "schedule.csv"
        schedule.write_text("item_id,need_by_date\nSWGR-480V-01,2027-03-01\nPANEL-LV-01,2027-06-01\n", encoding="utf-8")
        out = self._run(orders_path=str(orders), schedule_path=str(schedule))
        by = {p.item_id: p for p in out.result.predictions}
        self.assertEqual(by["SWGR-480V-01"].arrival_latest, date(2027, 10, 12))  # Dec 1 + 315 days
        self.assertEqual(by["CHILLER-01"].basis, "none")  # no lead time and no chiller figures
        self.assertEqual(by["PANEL-LV-01"].category, "panelboard")

    def test_every_market_row_needs_a_public_link(self) -> None:
        bad = [_row("X1", "switchgear_lv", 20, 40, "2026-01", "Pub", "LV switchgear 20 to 40 weeks",
                    url="simulated://x")]
        with self.assertRaisesRegex(ValueError, "public http"):
            self._run(bad, items=[ItemRequest(item_id="SWGR-480V-01")])

    def test_same_input_gives_the_same_answer(self) -> None:
        a = self._run(items=[ItemRequest(item_id="SWGR-480V-01")]).result.predictions
        b = self._run(items=[ItemRequest(item_id="SWGR-480V-01")]).result.predictions
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
