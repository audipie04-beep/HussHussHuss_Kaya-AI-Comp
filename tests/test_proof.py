"""Tests for shared.proof: a quote counts as found only if copying it kept its meaning.

Run: python -m unittest tests.test_proof
"""

import unittest
from pathlib import Path

from shared.documents import Document
from shared.proof import quote_found, verify
from shared.schemas import Evidence, Finding


class QuoteFound(unittest.TestCase):
    def test_rejects_quotes_that_drop_or_add_a_negation(self) -> None:
        cases = [
            # copied from just after "Not": an exact copy that says the opposite
            ("Included: offloading, rigging and setting in place by our crew.",
             "Not included: offloading, rigging and setting in place by our crew."),
            # cut from the middle of a word
            ("insured during transit", "Equipment is uninsured during transit."),
            ("compliant with UL 1558", "The enclosure is non-compliant with UL 1558."),
            # a near match that adds a "not" at the start
            ("Not included: offloading, rigging and setting in place by our crew.",
             "Included: offloading, rigging and setting in place by our crew."),
            # a near match that drops a "not" at the end
            ("Warranty: five years parts and labor from the date of commissioning of the equipment, included",
             "Warranty: five years parts and labor from the date of commissioning of the equipment, not included."),
        ]
        for quote, text in cases:
            with self.subTest(quote=quote):
                self.assertFalse(quote_found(quote, text))

    def test_still_finds_ordinary_quotes(self) -> None:
        cases = [
            ("Freight to the jobsite is not included.", "Notes:\n- Freight to the jobsite is not included.\n"),
            ("Startup | Included", "Spare fuses | No\nStartup | Included\n"),  # the "No" belongs to the row above
            ("1234 switchgear lineup", "Model No 1234 switchgear lineup"),  # "No" as in number
            ("included: training", "Option A - not included: training. Option B - included: training."),
            ("Lead time: 30 to 34 weeks after approved drawngs", "Lead time: 30 to 34 weeks after approved drawings."),
            ("kA RMS symmetrical at 480V AC", "Interrupting rating: 65kA RMS symmetrical at 480V AC."),
            ("PRICE:  $193,500.00", "Price: $193,500.00 USD"),
        ]
        for quote, text in cases:
            with self.subTest(quote=quote):
                self.assertTrue(quote_found(quote, text))

    def test_verify_flags_a_finding_whose_quote_hides_a_not(self) -> None:
        doc = Document("BID-V-A-R0", Path("vendor_a.txt"), ["Not included: offloading and rigging."])
        finding = Finding(finding_id="F-1", topic="V-A/offloading", status="complies", explanation="x",
                          confidence=0.9, evidence=[Evidence(doc_id="BID-V-A-R0", file="vendor_a.txt", page=1,
                                                             quote="Included: offloading and rigging.")])
        verify([finding], {doc.doc_id: doc})
        self.assertFalse(finding.evidence[0].verified)
        self.assertTrue(finding.needs_human)


if __name__ == "__main__":
    unittest.main()
