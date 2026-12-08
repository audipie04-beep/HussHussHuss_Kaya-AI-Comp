"""The code checks added after review must not flag the real test cases (data/bids/case_01..05),
and the eval must count every case and every over-flagged term. No model calls.

Run: python -m pytest -q agents/bid_leveler/tests
"""

import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from agents.bid_leveler import agent as A
from agents.bid_leveler import eval as E
from agents.bid_leveler.tests.helpers import Bids
from shared.documents import load

# The practice cases we wrote while building the agent. case_06 is a blind test written by someone who
# hadn't seen the agent, so it is only ever scored with eval.py, never used to check the agent's internals.
CASES = sorted(c for c in Path("data/bids").glob("case_0*") if c.name != "case_06")


def lines_with(docs, number: float):
    """(doc, page, line) for every line of the bid files that has this number in it."""
    return [(doc, page, line.strip()) for doc in docs for page, text in enumerate(doc.pages, start=1)
            for line in text.splitlines() if any(abs(n - number) < 0.005 for n in A._numbers(line))]


class RealCasesStayClean(unittest.TestCase):
    """The answers in each case's answer key, quoted from the bid lines that state them, pass every check."""

    def test_answer_key_values_pass_the_new_checks(self) -> None:
        self.assertEqual(len(CASES), 5)
        for case in CASES:
            inp = json.loads((case / "input.json").read_text())
            key = json.loads((case / "expected.json").read_text())
            for vendor, want in key["bids"].items():
                files = sorted((b for b in inp["bids"] if b["vendor_id"] == vendor), key=lambda b: b.get("revision", 0))
                docs = [load(b["path"]) for b in files]
                with self.subTest(case=case.name, vendor=vendor):
                    if want.get("base_price"):
                        found = lines_with(docs, want["base_price"])
                        self.assertTrue(found)
                        for doc, page, line in found:
                            quote = A.Quote(text=line, page=page)
                            self.assertTrue(A._in_quote(want["base_price"], quote, doc), line)
                            self.assertIsNone(A._basis_issue(want["base_price"], quote, doc), line)
                            self.assertIsNone(A._STATES_CHANGE.search(A._flat(line)), line)
                    for item, price in (want.get("quoted_adders") or {}).items():
                        for doc, page, line in lines_with(docs, price):
                            self.assertIsNone(A._basis_issue(price, A.Quote(text=line, page=page), doc), line)
                    lead = A.Extract(amends_previous=False, base_price=None, currency=None, price_quote=None,
                                     lead_time_weeks_min=None, lead_time_weeks_max=1, lead_time_quote=None,
                                     validity_days=None, scope=[], terms=[])
                    for doc in docs:
                        for page, text in enumerate(doc.pages, start=1):
                            for line in (x.strip() for x in text.splitlines() if "lead time" in x.lower()):
                                lead.lead_time_quote = A.Quote(text=line, page=page)
                                self.assertIsNone(A._lead_unit_issue(lead, doc), line)
                    if want.get("validity_days"):
                        self.assertTrue(A._validity_in(want["validity_days"], lead, docs[::-1]))
                    self.assertTrue(all(A._currency_in("USD", doc) for doc in docs))
                    for model in want.get("model_numbers", []):
                        self.assertTrue(A._model_in(model, docs[-1]))
                        self.assertIsNone(A._product_mismatch(vendor, [model], inp["spec_documents"][vendor]))

    def test_revisions_in_the_cases_are_not_large_price_jumps(self) -> None:
        # case_01 V-B: 204,500 -> 199,800 (-2.3%); case_03 V-G: 236,400 -> 229,900 (-2.7%)
        for before, after in ((204500, 199800), (236400, 229900)):
            self.assertLess(abs(after - before), A.PRICE_JUMP * before)


class EvalCountsEverything(unittest.TestCase):
    def test_a_case_that_fails_to_run_is_counted(self) -> None:
        with mock.patch.object(E, "run", side_effect=RuntimeError("429 daily limit")), \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            totals = E.main(["data/bids/case_01"])
        self.assertEqual(totals["ran"], [0, 1])
        self.assertIn("Cases run: 0/1", printed.getvalue())

    def test_an_over_flagged_risky_term_is_counted(self) -> None:
        bids = Bids()
        try:
            bids.bid("V-1", "a.txt", "$200,000.00", terms=[A.Term(kind="payment", summary="net 30", risky=True,
                                                                   quote=A.Quote(text="Payment terms: net 30.", page=1))])
            out = bids.run()
        finally:
            bids.close()
        scope = {name: "included" for name in A.SCOPE}
        checks, _ = E.score(out, {"recommended_vendor_id": "V-1", "bids": {"V-1": {"scope": scope, "risky_terms": []}}})
        self.assertEqual(checks["risky_terms_extra"], [0, 1])
        clean, _ = E.score(out, {"recommended_vendor_id": "V-1",
                                 "bids": {"V-1": {"scope": scope, "risky_terms": ["payment"]}}})
        self.assertNotIn("risky_terms_extra", clean)  # clean: a term the key calls risky


if __name__ == "__main__":
    unittest.main()
