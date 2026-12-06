"""Tests for the schedule impact simulator: each rule against a hand-computed answer.

Run: python -m pytest -q agents/schedule_impact
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path

from agents.schedule_impact.agent import Delivery, Input, run

HEADER = ("activity_id,name,duration_days,duration_min,duration_max,predecessors,needs_item,"
          "milestone_target,approves_item,actual_start,actual_finish,remaining_days")


def _csv(folder: Path, rows: list[str]) -> str:
    path = folder / "activities.csv"
    path.write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return str(path)


def _row(aid, dur, preds="", needs="", target="", lo="", hi="", approves="", start="", finish="", remaining=""):
    return f"{aid},{aid} work,{dur},{lo},{hi},{preds},{needs},{target},{approves},{start},{finish},{remaining}"


class ScheduleImpactTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, rows, deliveries=(), calendar="calendar_days", data_date=date(2027, 1, 1), **kw):
        return run(Input(activities_path=_csv(self.dir, rows), data_date=data_date, calendar=calendar,
                         deliveries=list(deliveries), **kw))

    def _m(self, out, mid):
        return next(m for m in out.result.milestones if m.activity_id == mid)

    # --- critical path conventions ---

    def test_finish_to_start_chain_and_milestone_day(self) -> None:
        # A works Jan 1-5, B Jan 6-8; the milestone happens the day B finishes.
        out = self._run([_row("A", 5), _row("B", 3, "A"), _row("M", 0, "B", target="2027-01-08")])
        m = self._m(out, "M")
        self.assertEqual((m.planned_finish, m.best_case, m.worst_case), (date(2027, 1, 8),) * 3)
        self.assertEqual(m.p_on_time, 1.0)
        self.assertEqual(m.critical_path, ["A", "B", "M"])

    def test_start_to_start_finish_to_finish_and_negative_lag(self) -> None:
        # A days 0-9. B SS+2: days 2-5. C FF-1 (3 days): finish >= day 8, so days 6-8. M after B and C: day 8.
        out = self._run([_row("A", 10), _row("B", 4, "ASS+2"), _row("C", 3, "AFF-1"), _row("M", 0, "B;C")])
        self.assertEqual(self._m(out, "M").planned_finish, date(2027, 1, 9))
        self.assertEqual(self._m(out, "M").critical_path, ["A", "C", "M"])

    def test_workdays_skip_weekends_and_holidays(self) -> None:
        # Thu 2026-12-24 is day 0; Fri 25 is a holiday; 3 days = Dec 24, 28, 29.
        out = self._run([_row("A", 3), _row("M", 0, "A")], calendar="workdays", data_date=date(2026, 12, 24),
                        holidays=[date(2026, 12, 25)])
        self.assertEqual(self._m(out, "M").planned_finish, date(2026, 12, 29))

    def test_done_and_in_progress_activities(self) -> None:
        # D finished in the past; P has 3 days left, so Q starts on day 3 (Jan 4) and finishes Jan 5.
        out = self._run([_row("D", 4, finish="2026-12-20"), _row("P", 10, "D", remaining="3"),
                         _row("Q", 2, "P"), _row("M", 0, "Q")])
        self.assertEqual(self._m(out, "M").planned_finish, date(2027, 1, 5))

    # --- deliveries ---

    def test_latest_safe_arrival_and_room(self) -> None:
        # A (5 days) needs X; M by Jan 31: A must start by Jan 27. X arrives Jan 20: 7 days of room.
        out = self._run([_row("A", 5, needs="X"), _row("M", 0, "A", target="2027-01-31")],
                        [Delivery(item_id="X", arrival_earliest=date(2027, 1, 20), arrival_latest=date(2027, 1, 20),
                                  source="PO-1")])
        item = out.result.items[0]
        self.assertEqual(item.latest_safe_arrival["M"], date(2027, 1, 27))
        self.assertEqual(item.room_days["M"], 7)
        self.assertEqual(self._m(out, "M").planned_finish, date(2027, 1, 24))
        finding = next(f for f in out.findings if f.topic == "X/schedule_room")
        self.assertEqual((finding.status, finding.needs_human), ("complies", False))

    def test_chance_on_time_matches_exact_math(self) -> None:
        # X uniform over Jan 20..Feb 9 (21 days); on time only if it arrives by Jan 27: exactly 8/21.
        out = self._run([_row("A", 5, needs="X"), _row("M", 0, "A", target="2027-01-31")],
                        [Delivery(item_id="X", arrival_earliest=date(2027, 1, 20), arrival_latest=date(2027, 2, 9),
                                  source="PO-1")], simulations=20000)
        self.assertAlmostEqual(self._m(out, "M").p_on_time, 8 / 21, delta=0.015)
        m = self._m(out, "M")
        self.assertEqual((m.best_case, m.worst_case), (date(2027, 1, 24), date(2027, 2, 13)))
        self.assertTrue(m.p10 <= m.p50 <= m.p90)
        f = next(f for f in out.findings if f.topic == "milestone/M")
        self.assertEqual((f.status, f.needs_human), ("deviates", True))

    def test_lead_time_from_approval_moves_with_the_approval_activity(self) -> None:
        # Approval takes Jan 1-10; the bid assumed approval on the Jan 1 order date: 9 days later.
        out = self._run([_row("AP", 10, approves="X"), _row("A", 2, needs="X"), _row("M", 0, "A")],
                        [Delivery(item_id="X", arrival_earliest=date(2027, 1, 20), arrival_latest=date(2027, 1, 20),
                                  source="bid V-1", vendor_id="V-1", counts_from_approval=True,
                                  order_date=date(2027, 1, 1))])
        self.assertEqual(self._m(out, "M").planned_finish, date(2027, 1, 30))  # arrives Jan 29, works Jan 29-30
        self.assertEqual(out.result.items[0].planned_arrival_latest, date(2027, 1, 29))

    def test_the_later_delivery_drives_the_milestone(self) -> None:
        out = self._run([_row("A", 2, needs="X"), _row("B", 2, needs="Y"), _row("M", 0, "A;B")],
                        [Delivery(item_id="X", arrival_earliest=date(2027, 1, 5), arrival_latest=date(2027, 1, 10),
                                  source="PO-1"),
                         Delivery(item_id="Y", arrival_earliest=date(2027, 2, 1), arrival_latest=date(2027, 2, 10),
                                  source="PO-2")])
        drivers = {d.item_id: d.criticality for d in self._m(out, "M").drivers}
        self.assertEqual(drivers.get("Y"), 1.0)
        self.assertNotIn("X", drivers)

    def test_unknown_arrival_is_an_assumption_and_goes_to_a_person(self) -> None:
        out = self._run([_row("A", 2, needs="X"), _row("M", 0, "A", target="2027-03-01")],
                        [Delivery(item_id="X", source="PO-9", need_by=date(2027, 2, 1))])
        m = self._m(out, "M")
        self.assertEqual(m.relies_on_assumed_arrivals, ["X"])
        self.assertEqual(m.planned_finish, date(2027, 2, 2))  # assumed on site on its need-by date
        self.assertTrue(any("assumed on site on its need-by date" in a for a in out.result.assumptions))
        missing = next(f for f in out.findings if f.topic == "X/arrival")
        self.assertEqual((missing.status, missing.needs_human), ("missing", True))
        self.assertTrue(next(f for f in out.findings if f.topic == "milestone/M").needs_human)

    def test_need_by_later_than_the_network_allows_is_flagged(self) -> None:
        # The schedule says Feb 10, but M (Jan 31) needs X by Jan 27.
        out = self._run([_row("A", 5, needs="X"), _row("M", 0, "A", target="2027-01-31")],
                        [Delivery(item_id="X", arrival_earliest=date(2027, 1, 20), arrival_latest=date(2027, 1, 20),
                                  source="PO-1", need_by=date(2027, 2, 10))])
        f = next(f for f in out.findings if f.topic == "X/schedule_room")
        self.assertTrue(f.needs_human)
        self.assertIn("14 days later than the network allows", f.explanation)

    # --- award scenarios, evidence, determinism ---

    def test_bid_scenarios_from_a_delivery_output(self) -> None:
        payload = {
            "agent": "delivery_risk", "item_id": "X",
            "result": {"leader_vendor_id": None, "bids": [
                {"vendor_id": "V-1", "need_by": "2027-02-01", "arrival_earliest": "2027-01-08",
                 "arrival_latest": "2027-01-08", "counts_from_approval": False, "spec_verdict": "fails"},
                {"vendor_id": "V-2", "need_by": "2027-02-01", "arrival_earliest": "2027-01-20",
                 "arrival_latest": "2027-01-25", "counts_from_approval": False, "spec_verdict": "passes"}]},
            "findings": [{"topic": "V-2/delivery", "found": "arrives 2027-01-20 to 2027-01-25 if ordered 2027-01-01",
                          "evidence": [{"doc_id": "BID-V-2", "file": "v2.txt", "page": 1,
                                        "quote": "Lead time: 3 weeks.", "verified": True}]}],
        }
        out = run(Input(activities_path=_csv(self.dir, [_row("A", 2, needs="X"), _row("M", 0, "A", target="2027-01-31")]),
                        data_date=date(2027, 1, 1), calendar="calendar_days", delivery_outputs=[payload]))
        self.assertIn("bid V-2", out.result.scenario)  # the earliest bid that doesn't fail spec
        by = {s.vendor_id: s for s in out.result.bid_scenarios}
        self.assertEqual(by["V-1"].p50["M"], date(2027, 1, 9))  # arrives Jan 8, works Jan 8-9
        self.assertEqual(by["V-1"].spec_verdict, "fails")
        self.assertIn("V-1 (fails spec)", out.result.summary)
        milestone = next(f for f in out.findings if f.topic == "milestone/M")
        self.assertEqual([(e.doc_id, e.verified) for e in milestone.evidence],
                         [("ACTIVITIES", True), ("BID-V-2", True)])  # its row, and the driving delivery's quote
        room = next(f for f in out.findings if f.topic == "X/schedule_room")
        self.assertIn(("BID-V-2", True), [(e.doc_id, e.verified) for e in room.evidence])

    def test_same_input_gives_the_same_answer(self) -> None:
        rows = [_row("A", 5, lo="3", hi="9", needs="X"), _row("M", 0, "A", target="2027-01-31")]
        ds = [Delivery(item_id="X", arrival_earliest=date(2027, 1, 10), arrival_latest=date(2027, 1, 30), source="PO-1")]
        a, b = self._run(rows, ds), self._run(rows, ds)
        self.assertEqual(a.result.milestones, b.result.milestones)

    def test_bad_schedules_fail_with_a_clear_message(self) -> None:
        cases = {
            "loops: A -> B -> A": [_row("A", 1, "B"), _row("B", 1, "A"), _row("M", 0, "B")],
            "predecessor Z, which is not in the file": [_row("A", 1, "Z"), _row("M", 0, "A")],
            "duration_min <= duration_days <= duration_max": [_row("A", 3, lo="5"), _row("M", 0, "A")],
            "not a YYYY-MM-DD date": [_row("A", 1), _row("M", 0, "A", target="31/01/2027")],
            "appears twice": [_row("A", 1), _row("A", 2), _row("M", 0, "A")],
        }
        for message, rows in cases.items():
            with self.subTest(message):
                with self.assertRaisesRegex(ValueError, message.replace("(", r"\(").replace(")", r"\)")):
                    self._run(rows)


if __name__ == "__main__":
    unittest.main()
