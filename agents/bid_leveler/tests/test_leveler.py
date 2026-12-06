"""Regression tests for the bid leveler, with the model's answers built by hand (no model calls).

Each class covers one review finding: tests that a bad input is caught or handed to a person, and a
clean case showing an ordinary bid is still not flagged.

Run: python -m pytest -q agents/bid_leveler/tests
"""

import unittest

from agents.bid_leveler import agent as A
from agents.bid_leveler.tests.helpers import LEAD, LINES, Bids, answer, bid, finding, q

LETTER_REST = "All other terms and conditions remain as stated in Revision 0."


def none_mentioned() -> list[A.ScopeItem]:
    return [A.ScopeItem(scope=n, status="not_mentioned", detail="", quote=None, price_if_added=None,
                        price_quote=None) for n in A.SCOPE]


def letter_answer(price=None, price_line=None, terms=()) -> A.Extract:
    return A.Extract(amends_previous=True, base_price=price, currency="USD" if price else None,
                     price_quote=q(price_line) if price_line else None, lead_time_weeks_min=None,
                     lead_time_weeks_max=None, lead_time_quote=None, validity_days=None,
                     scope=none_mentioned(), terms=list(terms))


class Case(unittest.TestCase):
    def setUp(self) -> None:
        self.bids = Bids()

    def tearDown(self) -> None:
        self.bids.close()

    def assertHandsOff(self, output, words: str) -> None:
        rec = finding(output, "recommendation")
        self.assertTrue(output.needs_human)
        self.assertTrue(rec.needs_human)
        self.assertLessEqual(rec.confidence, 0.5)
        self.assertIn(words, output.human_reason)

    def assertDecidesAlone(self, output) -> None:
        rec = finding(output, "recommendation")
        self.assertEqual(rec.status, "complies", output.human_reason)
        self.assertFalse(output.needs_human, output.human_reason)


class Clean(Case):
    def test_three_complete_bids_far_apart_are_decided_without_a_person(self) -> None:
        self.bids.bid("V-1", "a.txt", "$200,000.00")
        self.bids.bid("V-2", "b.txt", "$206,000.00")
        self.bids.bid("V-3", "c.txt", "$212,000.00")
        out = self.bids.run()
        self.assertEqual(out.result.recommended_vendor_id, "V-1")
        self.assertDecidesAlone(out)
        self.assertTrue(all(e.verified for f in out.findings for e in f.evidence))
        self.assertEqual(bid(out, "V-1").validity_days, 60)
        self.assertEqual(bid(out, "V-1").currency, "USD")
        self.assertEqual((bid(out, "V-1").lead_time_weeks_min, bid(out, "V-1").lead_time_weeks_max), (30, 32))


class RevisionLetters(Case):  # finding 1
    def rev0(self) -> None:
        self.bids.bid("V-G", "g_rev0.txt", "$236,400.00", revision=0)
        self.bids.bid("V-H", "h.txt", "$229,000.00")

    def test_a_letter_that_states_a_deduction_without_a_new_total_goes_to_a_person(self) -> None:
        self.rev0()
        line = "1. Deduct $12,000.00 from the base price for value engineering (aluminum bus in lieu of copper)."
        self.bids.add("V-G", "g_rev1.txt", f"Revision 1\n{line}\n{LETTER_REST}\n", letter_answer(
            terms=[A.Term(kind="other", summary="Deduct $12,000", risky=False,
                          quote=q("Deduct $12,000.00 from the base price for value engineering"))]), revision=1)
        out = self.bids.run()
        price = finding(out, "V-G/price")
        self.assertEqual(price.status, "unclear")
        self.assertTrue(price.needs_human)
        self.assertIn(line, [e.quote for e in price.evidence])  # the letter's own words, verified
        self.assertTrue(all(e.verified for e in price.evidence))
        self.assertHandsOff(out, "Deduct $12,000.00")

    def test_a_deduction_read_as_the_base_price_goes_to_a_person(self) -> None:
        self.rev0()
        line = "Deduct $12,000.00 from the base price for value engineering."
        self.bids.add("V-G", "g_rev1.txt", f"Revision 1\n{line}\n{LETTER_REST}\n",
                      letter_answer(12000, line), revision=1)
        out = self.bids.run()
        self.assertEqual(finding(out, "V-G/price").status, "unclear")
        self.assertHandsOff(out, "V-G can't be confirmed")

    def test_a_large_unexplained_price_change_between_revisions_goes_to_a_person(self) -> None:
        self.rev0()
        self.bids.bid("V-G", "g_rev1.txt", "$120,000.00", revision=1)
        out = self.bids.run()
        self.assertEqual(finding(out, "V-G/price").status, "unclear")
        self.assertHandsOff(out, "-49% from revision 0")

    def test_clean_a_letter_with_a_new_total_carries_the_rest_over_unflagged(self) -> None:
        self.bids.bid("V-G", "g_rev0.txt", "$236,400.00", revision=0)
        self.bids.bid("V-H", "h.txt", "$245,000.00")
        line = "1. The base price is revised to $229,900.00 USD."
        self.bids.add("V-G", "g_rev1.txt", f"Revision 1\n{line}\n{LETTER_REST}\n",
                      letter_answer(229900, line), revision=1)
        out = self.bids.run()
        self.assertEqual(finding(out, "V-G/price").status, "complies")
        self.assertIsNone(bid(out, "V-G").price_issue)
        self.assertEqual(bid(out, "V-G").scope["freight"], "included")  # carried from revision 0
        self.assertEqual(out.result.revisions[0].price_change, -6500)
        self.assertDecidesAlone(out)


class UnitsAndBasis(Case):  # finding 2
    def test_a_number_must_be_a_whole_number_of_its_quote(self) -> None:
        path = self.bids.write("x.txt", "Base price: $1,935,000.00 USD\nBase price: $193,500.00 USD")
        doc = A.load(path)
        for wrong in (193500, 19350, 3500, 1935):
            self.assertFalse(A._in_quote(wrong, q("Base price: $1,935,000.00 USD"), doc), wrong)
        self.assertTrue(A._in_quote(193500, q("Base price: $193,500.00 USD"), doc))  # clean
        self.assertTrue(A._in_quote(1935000, q("Base price: $1,935,000.00 USD"), doc))  # clean

    def test_a_price_per_section_goes_to_a_person(self) -> None:
        per_section = "$52,000.00 per section; four (4) sections required"
        self.bids.bid("V-U", "u.txt", per_section, reply=answer(52000, f"Base price: {per_section} USD", LINES))
        self.bids.bid("V-L", "l.txt", "$200,000.00")
        out = self.bids.run()
        self.assertEqual(finding(out, "V-U/price").status, "unclear")
        self.assertHandsOff(out, "per unit")

    def test_a_lead_time_in_months_is_not_reported_as_weeks(self) -> None:
        months = "Lead time: 12 to 14 months after approval of drawings."
        self.bids.bid("V-U", "u.txt", "$200,000.00", lead_line=months, lead=(12, 14))
        self.bids.bid("V-L", "l.txt", "$210,000.00")
        out = self.bids.run()
        self.assertIsNone(bid(out, "V-U").lead_time_weeks_max)
        self.assertEqual(finding(out, "V-U/lead_time").status, "unclear")
        self.assertTrue(out.needs_human)
        self.assertIn("lead time in weeks", " ".join(next(v for v in out.result.questions
                                                          if v.vendor_id == "V-U").questions))

    def test_a_rate_per_day_is_not_used_as_the_price_of_an_item(self) -> None:
        rate = "Startup and testing: excluded; available at $1,800.00 per day."
        self.bids.bid("V-U", "u.txt", "$200,000.00", overrides={"startup_testing": rate},
                      statuses={"startup_testing": "excluded"}, prices={"startup_testing": (1800, rate)})
        self.bids.bid("V-L", "l.txt", "$215,000.00")
        out = self.bids.run()
        self.assertNotIn("startup_testing", bid(out, "V-U").quoted_adders)
        self.assertTrue(finding(out, "V-U/startup_testing").needs_human)

    def test_clean_ordinary_wording_is_not_a_unit_price(self) -> None:
        total = "Total system price (2 UPS modules, 500 kVA each): $205,300.00"
        spares = "Spare parts per specification section 26 24 13"
        adder = "Field startup and testing is not included; it can be added for $5,400.00."
        lines = self.bids.bid("V-K", "k.txt", "$205,300.00", overrides={"spare_parts": spares, "startup_testing": adder},
                              statuses={"startup_testing": "excluded"}, prices={"startup_testing": (5400, adder)},
                              extra=total)
        self.bids.answers["k.txt"] = answer(205300, total, lines, statuses={"startup_testing": "excluded"},
                                            prices={"startup_testing": (5400, adder)})
        self.bids.bid("V-L", "l.txt", "$230,000.00")
        out = self.bids.run()
        self.assertEqual(finding(out, "V-K/price").status, "complies")
        self.assertEqual(bid(out, "V-K").quoted_adders, {"startup_testing": 5400})
        self.assertEqual(bid(out, "V-K").lead_time_weeks_max, 32)
        self.assertDecidesAlone(out)


class NearTies(Case):  # finding 3
    def test_an_exact_tie_goes_to_a_person(self) -> None:
        self.bids.bid("V-1", "a.txt", "$200,000.00")
        self.bids.bid("V-2", "b.txt", "$200,000.00")
        self.assertHandsOff(self.bids.run(), "too close to call")

    def test_a_gap_under_one_percent_goes_to_a_person(self) -> None:
        self.bids.bid("V-1", "a.txt", "$200,000.00")
        self.bids.bid("V-2", "b.txt", "$200,050.00")
        self.assertHandsOff(self.bids.run(), "V-2 is within 1%")

    def test_clean_a_two_percent_gap_is_decided(self) -> None:
        self.bids.bid("V-1", "a.txt", "$200,000.00")
        self.bids.bid("V-2", "b.txt", "$204,000.00")
        self.assertDecidesAlone(self.bids.run())


class DoubtfulPrices(Case):  # finding 4
    def test_a_bid_with_no_price_found_keeps_the_decision_with_a_person(self) -> None:
        lines = self.bids.bid("V-C", "c.txt", "$185,000.00")
        self.bids.answers["c.txt"] = answer(None, None, lines)
        self.bids.bid("V-A", "a.txt", "$200,000.00")
        self.bids.bid("V-B", "b.txt", "$210,000.00")
        out = self.bids.run()
        self.assertEqual(finding(out, "recommendation").status, "unclear")
        self.assertHandsOff(out, "V-C can't be confirmed: no base price found")

    def test_a_rival_price_not_in_its_quote_keeps_the_decision_with_a_person(self) -> None:
        lines = self.bids.bid("V-C", "c.txt", "$185,000.00")
        self.bids.answers["c.txt"] = answer(285000, "Base price: $185,000.00 USD", lines)
        self.bids.bid("V-A", "a.txt", "$200,000.00")
        self.bids.bid("V-B", "b.txt", "$210,000.00")
        out = self.bids.run()
        self.assertHandsOff(out, "V-C can't be confirmed")

    def test_clean_a_failing_bid_with_no_price_does_not_block_the_decision(self) -> None:
        lines = self.bids.bid("V-C", "c.txt", "$185,000.00")
        self.bids.answers["c.txt"] = answer(None, None, lines)
        self.bids.bid("V-A", "a.txt", "$200,000.00")
        self.bids.bid("V-B", "b.txt", "$210,000.00")
        out = self.bids.run(spec_verdicts={"V-A": "passes", "V-B": "passes", "V-C": "fails"})
        self.assertEqual(finding(out, "recommendation").status, "complies")


class Failures(Case):  # finding 5
    def three(self, reply_c) -> None:
        self.bids.bid("V-A", "a.txt", "$200,000.00")
        self.bids.bid("V-B", "b.txt", "$210,000.00")
        self.bids.bid("V-C", "c.txt", "$185,000.00", reply=reply_c)

    def test_a_failed_model_call_flags_that_bid_and_the_run_finishes(self) -> None:
        self.three(RuntimeError("Reply did not match the expected schema"))
        out = self.bids.run()
        self.assertTrue(finding(out, "V-C/bid_file").needs_human)
        self.assertEqual(bid(out, "V-C").leveled_price, None)
        self.assertHandsOff(out, "V-C can't be confirmed")
        self.assertNotIn("V-C", [v.vendor_id for v in out.result.questions])  # our failure, not the vendor's

    def test_a_failed_retry_keeps_the_first_answer(self) -> None:
        first = answer(185000, "Base price: $185,000.00 USD", LINES, models=("ZZZ-9999",))  # not in the bid: retry
        self.three([first, RuntimeError("429 quota exhausted")])
        out = self.bids.run()
        self.assertEqual(bid(out, "V-C").base_price, 185000)
        self.assertEqual(bid(out, "V-C").model_numbers, [])
        self.assertIn("retry failed", out.result.self_corrections[0])

    def test_a_missing_bid_file_flags_that_bid_and_the_run_finishes(self) -> None:
        self.three(None)
        self.bids.files[-1] = A.BidFile(vendor_id="V-C", path=str(self.bids.dir / "missing.pdf"))
        out = self.bids.run()
        self.assertIn("FileNotFoundError", finding(out, "V-C/bid_file").explanation)
        self.assertHandsOff(out, "V-C can't be confirmed")

    def test_a_missing_datasheet_is_reported_not_raised(self) -> None:
        self.bids.bid("V-A", "a.txt", "$200,000.00", models=("APX-LV2000-480",), extra="Model APX-LV2000-480")
        self.bids.bid("V-B", "b.txt", "$210,000.00")
        out = self.bids.run(spec_documents={"V-A": [str(self.bids.dir / "missing.pdf")]})
        self.assertIn("couldn't be opened", out.human_reason)

    def test_clean_when_every_call_fails_the_output_says_so(self) -> None:
        self.bids.bid("V-A", "a.txt", "$200,000.00", reply=RuntimeError("quota"))
        out = self.bids.run()
        self.assertIsNone(out.result.recommended_vendor_id)
        self.assertTrue(out.needs_human)
        self.assertIsNone(out.model)


class Duplicates(Case):  # finding 6
    def test_two_files_with_the_same_vendor_and_revision_go_to_a_person(self) -> None:
        self.bids.bid("V-A", "a1.txt", "$190,000.00")
        self.bids.bid("V-A", "a2.txt", "$210,000.00")
        self.bids.bid("V-C", "c.txt", "$205,000.00")
        out = self.bids.run()
        self.assertHandsOff(out, "V-A has 2 bid files with revision 0 (a1.txt, a2.txt)")
        self.assertTrue(all(e.verified for f in out.findings for e in f.evidence))  # doc IDs stay unique

    def test_clean_distinct_revisions_are_not_duplicates(self) -> None:
        self.bids.bid("V-A", "a0.txt", "$204,500.00", revision=0)
        self.bids.bid("V-A", "a1.txt", "$199,800.00", revision=1)
        self.bids.bid("V-C", "c.txt", "$215,000.00")
        out = self.bids.run()
        self.assertEqual(bid(out, "V-A").base_price, 199800)
        self.assertDecidesAlone(out)


class ValidityAndCurrency(Case):  # finding 7
    def test_validity_and_currency_not_in_the_bid_are_dropped_and_flagged(self) -> None:
        self.bids.bid("V-V", "v.txt", "$200,000.00", validity_line="This proposal is valid for 15 days.",
                      validity=90, currency="EUR")
        self.bids.bid("V-W", "w.txt", "$215,000.00")
        out = self.bids.run()
        self.assertIsNone(bid(out, "V-V").validity_days)
        self.assertIsNone(bid(out, "V-V").currency)
        self.assertTrue(finding(out, "V-V/validity_days").needs_human)
        self.assertTrue(finding(out, "V-V/currency").needs_human)

    def test_clean_firm_for_twenty_days_and_a_dollar_sign_are_kept(self) -> None:
        self.bids.bid("V-V", "v.txt", "$200,000.00", validity_line="Prices firm for 20 days.", validity=20)
        self.bids.bid("V-W", "w.txt", "$215,000.00")
        out = self.bids.run()
        self.assertEqual(bid(out, "V-V").validity_days, 20)
        self.assertEqual(bid(out, "V-V").currency, "USD")
        self.assertDecidesAlone(out)


class WarrantyAndSingleBid(Case):  # findings 9 and 10
    def test_a_winner_without_a_warranty_goes_to_a_person(self) -> None:
        self.bids.bid("V-NW", "nw.txt", "$198,000.00", overrides={"warranty": "Warranty: not included."},
                      statuses={"warranty": "excluded"})
        self.bids.bid("V-1", "a.txt", "$210,000.00")
        self.assertHandsOff(self.bids.run(), "V-NW excludes the manufacturer's warranty")

    def test_a_single_bid_goes_to_a_person(self) -> None:
        self.bids.bid("V-1", "a.txt", "$200,000.00")
        self.assertHandsOff(self.bids.run(), "only bid that can be ranked")


class CrossCurrency(Case):  # finding 11
    def test_an_item_price_in_another_currency_is_not_borrowed(self) -> None:
        adder = "Startup and testing: excluded, add EUR 40,000.00."
        lines = dict(LINES, startup_testing=adder)
        self.bids.add("V-E", "e.txt", "Base price: EUR 150,000.00\n" + "\n".join(lines.values()) + f"\n{LEAD}\n",
                      answer(150000, "Base price: EUR 150,000.00", lines, currency="EUR", validity=None,
                             statuses={"startup_testing": "excluded"}, prices={"startup_testing": (40000, adder)},
                             terms=[]))
        self.bids.bid("V-U", "u.txt", "$200,000.00", overrides={"startup_testing": "Startup: not included."},
                      statuses={"startup_testing": "excluded"})
        out = self.bids.run(spec_verdicts={"V-E": "fails", "V-U": "passes"})
        self.assertNotIn("V-E", bid(out, "V-U").estimate_sources["startup_testing"])

    def test_clean_an_item_price_in_the_same_currency_is_borrowed(self) -> None:
        adder = "Startup and testing: excluded, add $6,800.00."
        self.bids.bid("V-E", "e.txt", "$190,000.00", overrides={"startup_testing": adder},
                      statuses={"startup_testing": "excluded"}, prices={"startup_testing": (6800, adder)})
        self.bids.bid("V-U", "u.txt", "$200,000.00", overrides={"startup_testing": "Startup: not included."},
                      statuses={"startup_testing": "excluded"})
        out = self.bids.run()
        self.assertEqual(bid(out, "V-U").estimates["startup_testing"], 6800)


class ModelNumbers(Case):  # findings 12 and 14
    def datasheet(self, text: str) -> str:
        return self.bids.write("datasheet.txt", text)

    def test_a_model_number_does_not_match_across_words(self) -> None:
        self.bids.bid("V-A", "a.txt", "$200,000.00", models=("AX-4000",), extra="Model AX-4000")
        self.bids.bid("V-B", "b.txt", "$215,000.00")
        out = self.bids.run(spec_documents={"V-A": [self.datasheet("Series ZT switchboard. Rated max 4000A.")]})
        self.assertIn("doesn't appear in the datasheets", out.human_reason)

    def test_an_amendment_keeps_the_model_number_of_the_bid_it_amends(self) -> None:
        self.bids.bid("V-A", "a0.txt", "$200,000.00", revision=0, models=("BL-4800X",), extra="Model BL-4800X")
        line = "1. The base price is revised to $199,000.00 USD."
        self.bids.add("V-A", "a1.txt", f"Revision 1\n{line}\n{LETTER_REST}\n", letter_answer(199000, line), revision=1)
        self.bids.bid("V-B", "b.txt", "$215,000.00")
        out = self.bids.run(spec_documents={"V-A": [self.datasheet("Model ZZ-1000 switchboard.")]})
        self.assertEqual(bid(out, "V-A").model_numbers, ["BL-4800X"])
        self.assertIn("doesn't appear in the datasheets", out.human_reason)

    def test_items_the_model_leaves_out_of_a_letter_are_carried_over(self) -> None:
        self.bids.bid("V-A", "a0.txt", "$200,000.00", revision=0)
        line = "1. The base price is revised to $199,000.00 USD."
        reply = letter_answer(199000, line)
        reply.scope = []  # the model reported no scope items for the letter
        self.bids.add("V-A", "a1.txt", f"Revision 1\n{line}\n{LETTER_REST}\n", reply, revision=1)
        self.bids.bid("V-B", "b.txt", "$215,000.00")
        out = self.bids.run()
        self.assertEqual(set(bid(out, "V-A").scope.values()), {"included"})

    def test_clean_the_same_model_number_with_other_separators_matches(self) -> None:
        self.bids.bid("V-A", "a.txt", "$200,000.00", models=("APX-LV2000-480",), extra="Model APX-LV2000-480")
        self.bids.bid("V-B", "b.txt", "$215,000.00")
        out = self.bids.run(spec_documents={"V-A": [self.datasheet("APX LV2000 480 low-voltage switchgear")]})
        self.assertNotIn("doesn't appear in the datasheets", out.human_reason or "")
        self.assertNotIn("doesn't appear in the datasheets", " ".join(out.result.reasons))


if __name__ == "__main__":
    unittest.main()
