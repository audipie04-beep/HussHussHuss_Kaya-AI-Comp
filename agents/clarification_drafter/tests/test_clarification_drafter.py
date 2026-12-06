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


# ---- shorter emails: a per-vendor limit, and leveler questions the documents already answer ----
def _spec_finding(topic, status, needs_human=False, verified=True):
    return {"finding_id": f"F-{topic}", "topic": topic, "status": status, "expected": "x",
            "found": None if status == "missing" else "y", "explanation": "", "needs_human": needs_human,
            "evidence": [_ev("vendor_b", "vendor_b.pdf", f"{topic} quote", verified=verified)]}


def _spec_for(vendor_id, findings):
    return {"agent": "spec_compliance", "run_id": f"spec_{vendor_id}",
            "result": {"vendor_id": vendor_id, "verdict": "needs_review"}, "findings": findings}


WARRANTY_Q = "Does your price include manufacturer's warranty? Your bid doesn't mention it."
SPARES_Q = ("Does your price include spare parts or spare fuses? Your bid doesn't mention it. "
            "If not, what would it cost to add?")


class ShorterEmails(unittest.TestCase):
    def test_limit_asks_every_blocking_question_and_defers_the_rest(self) -> None:
        spec = _spec_for("V-B", [_spec_finding(t, "missing") for t in (
            "system_voltage", "warranty", "ul_standard",  # blocking
            "metering", "trip_unit", "factory_test",  # important
            "nameplate")])  # minor
        out = run(Input(spec_outputs=[spec], max_questions_per_vendor=4))
        asked = [(q.question_id, q.priority) for q in out.result.questions]
        self.assertEqual([p for _, p in asked], ["blocking"] * 3 + ["important"])
        self.assertEqual([q.question_id for q in out.result.deferred_questions], ["Q-005", "Q-006", "Q-007"])
        self.assertEqual([q.priority for q in out.result.deferred_questions], ["important", "important", "minor"])
        body = out.result.emails[0].body
        self.assertIn("3 lower-priority question(s)", body)
        self.assertNotIn("Nameplate", body.split("We have")[0])  # deferred: not among the numbered questions
        self.assertIn("held back", out.result.summary)

    def test_limit_never_holds_back_a_blocking_question(self) -> None:
        topics = ("system_voltage", "warranty", "ul_standard", "seismic", "breaker", "enclosure")
        out = run(Input(spec_outputs=[_spec_for("V-B", [_spec_finding(t, "missing") for t in topics])],
                        max_questions_per_vendor=2))
        self.assertEqual(len(out.result.questions), 6)
        self.assertEqual(out.result.deferred_questions, [])
        self.assertNotIn("lower-priority", out.result.emails[0].body)

    def test_leveler_question_answered_by_the_vendor_documents_is_dropped(self) -> None:
        spec = _spec_for("V-B", [_spec_finding("warranty", "complies")])
        leveler = _leveler([{"vendor_id": "V-B", "affects_recommendation": True, "questions": [WARRANTY_Q]}])
        out = run(Input(spec_outputs=[spec], bid_outputs=[leveler]))
        self.assertNotIn(("V-B", "warranty"), {(q.vendor_id, q.topic) for q in out.result.questions})
        self.assertEqual(len(out.result.dropped_as_answered), 1)
        self.assertIn("V-B/warranty", out.result.dropped_as_answered[0])
        self.assertIn("spec_V-B", out.result.dropped_as_answered[0])
        self.assertIn("already answer", out.result.summary)

    def test_questions_the_documents_do_not_answer_are_kept(self) -> None:
        cases = {
            "a person must still confirm the spec finding": [_spec_finding("warranty", "complies", needs_human=True)],
            "the spec quote was not verified": [_spec_finding("warranty", "complies", verified=False)],
            "the spec agent found a deviation": [_spec_finding("warranty", "deviates")],
        }
        for why, findings in cases.items():
            with self.subTest(why):
                leveler = _leveler([{"vendor_id": "V-B", "affects_recommendation": True, "questions": [WARRANTY_Q]}])
                out = run(Input(spec_outputs=[_spec_for("V-B", findings)], bid_outputs=[leveler]))
                kept = {(q.vendor_id, q.source_agent, q.topic) for q in out.result.questions}
                self.assertIn(("V-B", "bid_leveler", "warranty"), kept)
                self.assertEqual(out.result.dropped_as_answered, [])
        # Another vendor's documents answer nothing for this one; and a cost question is always asked.
        spec = _spec_for("V-C", [_spec_finding("warranty", "complies"), _spec_finding("spare_parts", "complies")])
        leveler = _leveler([{"vendor_id": "V-B", "affects_recommendation": True, "questions": [WARRANTY_Q]},
                            {"vendor_id": "V-C", "affects_recommendation": True, "questions": [SPARES_Q]}])
        out = run(Input(spec_outputs=[spec], bid_outputs=[leveler]))
        kept = {(q.vendor_id, q.topic) for q in out.result.questions if q.source_agent == "bid_leveler"}
        self.assertTrue({("V-B", "warranty"), ("V-C", "spare_parts")} <= kept)
        # A spec deviation question is never dropped either.
        out = run(Input(spec_outputs=[_spec_for("V-B", [_spec_finding("warranty", "deviates")])]))
        self.assertEqual([q.status for q in out.result.questions], ["deviates"])


# ---- review fixes: each regression case next to a clean case ----
# The two spec questions the leveler copied into V-C's list in highlights/loop_out/leveler_case_05.json.
COPIED_WARRANTY = ("Please confirm your product's warranty and provide supporting datasheet documentation. The spec "
                   "requires: \"Manufacturer Warranty: Minimum 5-year parts and labor warranty from date of commissioning.\"")
COPIED_METERING = ("Please clarify your product's metering and communications so we can confirm compliance. Your submittal "
                   "states: \"Communications: Digital meter included; Modbus TCP/IP available via optional communications "
                   "module.\" (vendor_c.pdf p.2). The spec requires: \"Metering and Communications: Digital power meter with "
                   "native Modbus TCP/IP Ethernet communications.\"")
OFFLOADING_Q = "Your bid excludes offloading, rigging and setting in place. What would it cost to add it?"


def _delivery(vendor, risk, days_late, status="deviates", checked=None, approval=False):
    bid = {"vendor_id": vendor, "need_by": "2027-03-01", "arrival_earliest": "2027-06-19",
           "arrival_latest": "2027-07-03", "days_late": days_late, "risk": risk, "counts_from_approval": approval}
    if checked is not None:
        bid["lead_time_checked"] = checked
    return {"agent": "delivery_risk", "result": {"bids": [bid]},
            "findings": [{"topic": f"{vendor}/delivery", "status": status,
                          "found": "arrives 2027-06-19 to 2027-07-03 if ordered 2026-12-05",
                          "evidence": [_ev(f"BID-{vendor}", "vendor_c.txt", "Lead time: 28 to 30 weeks after approved drawings.")]}]}


class ReviewFixes(unittest.TestCase):
    def test_leveler_questions_with_the_same_guessed_topic_are_all_asked(self) -> None:
        # Leveler output alone (no spec outputs): both copied spec questions used to become "bid_terms",
        # and the second was dropped without a trace.
        leveler = _leveler([{"vendor_id": "V-C", "affects_recommendation": True,
                             "questions": [OFFLOADING_Q, COPIED_WARRANTY, COPIED_METERING]}])
        out = run(Input(bid_outputs=[leveler]))
        asked = [q.question for q in out.result.questions if q.vendor_id == "V-C"]
        self.assertEqual(sorted(asked), sorted([OFFLOADING_Q, COPIED_WARRANTY, COPIED_METERING]))
        self.assertEqual({q.topic for q in out.result.questions if q.vendor_id == "V-C"},
                         {"offloading", "warranty", "metering_and_communications"})
        # A quote from the bid no longer decides the topic ("Delivery to the jobsite" inside an offloading question).
        freight = 'Does your price include delivery to the jobsite? Your bid says "FOB shipping point" (page 1). Please confirm either way.'
        offload = ('Does your price include offloading, rigging and setting in place? Your bid says "Delivery to the '
                   'jobsite by flatbed; unloading by others" (page 1). Please confirm either way.')
        out = run(Input(bid_outputs=[_leveler([{"vendor_id": "V-X", "affects_recommendation": True,
                                                "questions": [freight, offload]}])]))
        self.assertEqual(sorted(q.topic for q in out.result.questions), ["freight", "offloading"])
        # Clean: the same question in two leveler outputs is still asked once.
        twice = [_leveler([{"vendor_id": "V-B", "affects_recommendation": True, "questions": [OFFLOADING_Q]}])] * 2
        self.assertEqual(len(run(Input(bid_outputs=twice)).result.questions), 1)

    def test_a_second_delivery_question_on_a_topic_is_listed_not_lost(self) -> None:
        later = _delivery("V-C", "high", 124)
        later["result"]["bids"][0]["need_by"] = "2027-02-01"
        out = run(Input(delivery_outputs=[_delivery("V-C", "high", 124), later]))
        self.assertEqual(len(out.result.questions), 1)
        self.assertEqual(len(out.result.merged_duplicates), 1)
        self.assertIn("2027-02-01", out.result.merged_duplicates[0])
        self.assertIn("merged_duplicates", out.result.summary)
        self.assertEqual(run(Input(delivery_outputs=[_delivery("V-C", "high", 124)])).result.merged_duplicates, [])

    def test_unchecked_lead_time_asks_the_vendor_to_confirm_instead_of_stating_dates(self) -> None:
        for why, payload in {"older output: the finding is unclear": _delivery("V-C", "high", 124, status="unclear"),
                             "lead_time_checked is False, even when rated low": _delivery("V-C", "low", -10, checked=False)}.items():
            with self.subTest(why):
                q = run(Input(delivery_outputs=[payload])).result.questions[0]
                self.assertEqual((q.status, q.priority, q.topic), ("unclear", "blocking", "lead_time"))
                self.assertIn("Please confirm your lead time", q.question)
                self.assertNotIn("2027-06-19", q.question)  # the unchecked arrival dates are not stated as fact
                self.assertEqual([c.file for c in q.citations], ["vendor_c.txt"])
        # Clean: a checked late bid still gets the dated question, now saying approval is assumed same-day.
        q = run(Input(delivery_outputs=[_delivery("V-C", "high", 124, checked=True, approval=True)])).result.questions[0]
        self.assertEqual(q.status, "late")
        self.assertIn("with drawings approved the same day, it would arrive 2027-06-19 to 2027-07-03", q.question)
        self.assertEqual(run(Input(delivery_outputs=[_delivery("V-C", "low", -10, status="complies", checked=True)]))
                         .result.questions, [])

    def test_contradictions_come_first(self) -> None:
        spec = _spec_for("V-A", [_spec_finding("main_bus_material", "deviates"), _spec_finding("seismic", "missing")])
        spec["result"]["contradictions"] = [{
            "topic": "warranty", "claim_a": "five years per the brochure", "claim_b": "three years per the submittal",
            "evidence_a": _ev("brochure", "brochure.pdf", "Warranty: 5 years."),
            "evidence_b": _ev("submittal", "vendor_a.pdf", "Warranty: 3 years."), "verified": True}]
        out = run(Input(spec_outputs=[spec]))
        self.assertEqual([q.status for q in out.result.questions], ["contradiction", "deviates", "missing"])
        # Only the verified quotes are quoted; the model's claim_a/claim_b wording is not put in the vendor's mouth.
        q = out.result.questions[0].question
        self.assertIn('"Warranty: 5 years." (brochure.pdf p.1) vs "Warranty: 3 years." (vendor_a.pdf p.1)', q)
        self.assertNotIn("per the brochure", q)

    def test_model_summaries_are_described_without_quote_marks(self) -> None:
        spec = {"result": {"vendor_id": "V-A"}, "findings": [
            {"topic": "main_bus_material", "status": "deviates", "expected": "silver-plated copper", "found": "aluminium bus.",
             "evidence": [_ev("vendor_a", "vendor_a.pdf", "Bus: tin-plated aluminum.")]},
            {"topic": "trip_unit", "status": "unclear", "expected": "LSIG", "found": "LSI optional",
             "evidence": [_ev("vendor_a", "vendor_a.pdf", "Trip unit: LSI.")]}]}
        out = run(Input(spec_outputs=[spec]))
        dev, unclear = (next(q for q in out.result.questions if q.topic == t) for t in ("main_bus_material", "trip_unit"))
        for text in ("'silver-plated copper'", "'aluminium bus.'", "'LSIG'", "'LSI optional'"):
            self.assertNotIn(text, dev.question + unclear.question)
        self.assertIn("The spec requires silver-plated copper. As we read your documents, they offer aluminium bus.", dev.question)
        self.assertIn("they show LSI optional, against the required LSIG", unclear.question)
        self.assertIn('("Bus: tin-plated aluminum.")', out.result.emails[0].body)  # the verified quote is still cited
