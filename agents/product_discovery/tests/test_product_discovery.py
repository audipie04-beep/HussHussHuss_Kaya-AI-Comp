"""Unit and integration tests for Product Discovery (Expert 4).

Tests catalog-only search, verbatim model/manufacturer extraction, mandatory
Expert 1 verification loop, delivery timing cross-check, ranking, and human
escalation when no full match exists.

Run: .venv/bin/python -m unittest discover -s agents/product_discovery/tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.product_discovery.agent import Input, _extract_identity_from_doc, run
from agents.spec_compliance.agent import Result as SpecResult
from shared.documents import Document, load
from shared.schemas import AgentOutput, Evidence, Finding


def _fake_spec_output(vendor_id: str, verdict: str, complies: int, deviates: int, missing: int, unclear: int):
    findings = [
        Finding(
            finding_id="F-001",
            topic="system_voltage",
            status="complies",
            expected="480Y/277V",
            found="480Y/277V",
            explanation="Matches.",
            confidence=0.98,
            needs_human=False,
            evidence=[
                Evidence(
                    doc_id=vendor_id,
                    file=f"{vendor_id}.pdf",
                    page=1,
                    quote="480Y/277V",
                    verified=True,
                )
            ],
        )
    ]
    if missing:
        findings.append(
            Finding(
                finding_id="F-002",
                topic="warranty",
                status="missing",
                expected="5-year warranty",
                found=None,
                explanation="Missing warranty.",
                confidence=0.95,
                needs_human=True,
                evidence=[],
            )
        )
    return AgentOutput[SpecResult](
        agent="spec_compliance",
        run_id=f"spec_compliance_test_{vendor_id}",
        project_id="alpha",
        item_id="SWGR-480V-01",
        findings=findings,
        result=SpecResult(
            vendor_id=vendor_id,
            complies=complies,
            deviates=deviates,
            missing=missing,
            unclear=unclear,
            verdict=verdict,
        ),
        overall_confidence=0.95 if verdict == "passes" else 0.6,
        needs_human=(verdict != "passes"),
        model="mock-model",
        cost_usd=0.004,
        time_seconds=1.2,
    )


class ProductDiscoveryTests(unittest.TestCase):
    def test_verifies_catalog_candidates_and_ranks_full_before_partial(self) -> None:
        def _fake_run_spec(spec_inp):
            if spec_inp.vendor_id == "vendor_b":
                return _fake_spec_output("vendor_b", "passes", 14, 0, 0, 0)
            return _fake_spec_output("vendor_c", "needs_review", 12, 0, 1, 1)

        inp = Input(
            project_id="alpha",
            item_id="SWGR-480V-01",
            reason="failed_spec",
            spec_path="data/spec/spec.pdf",
            catalog_paths=[
                "data/datasheets/vendor_a.pdf",
                "data/datasheets/vendor_b.pdf",
                "data/datasheets/vendor_c.pdf",
            ],
            exclude_paths=["data/datasheets/vendor_a.pdf"],
            max_candidates=3,
        )

        with patch("agents.product_discovery.agent.run_spec_compliance", side_effect=_fake_run_spec):
            out = run(inp)

        self.assertEqual(out.agent, "product_discovery")
        self.assertEqual(out.result.catalog_scanned, 2)  # vendor_a excluded!
        self.assertEqual(out.result.full_matches, 1)
        self.assertEqual(out.result.partial_matches, 1)
        self.assertEqual(out.result.recommended_product_id, "vendor_b")
        self.assertEqual(out.result.alternatives[0].product_id, "vendor_b")
        self.assertEqual(out.result.alternatives[0].manufacturer, "Crestline Power")
        self.assertEqual(out.result.alternatives[0].model, "CLP-SG2000C")
        self.assertEqual(out.result.alternatives[0].spec_check_run_id, "spec_compliance_test_vendor_b")
        self.assertAlmostEqual(out.cost_usd, 0.008, places=4)
        # Identity quote verified verbatim against real PDF!
        self.assertTrue(out.findings[0].evidence[0].verified)

    def test_timing_crosscheck_downgrades_late_alternative_and_escalates(self) -> None:
        def _fake_run_spec(spec_inp):
            return _fake_spec_output(spec_inp.vendor_id, "passes", 14, 0, 0, 0)

        inp = Input(
            project_id="alpha",
            item_id="SWGR-480V-01",
            reason="too_late",
            spec_path="data/spec/spec.pdf",
            catalog_paths=["data/datasheets/vendor_b.pdf"],
            order_date="2026-01-01",
            need_by_date="2026-03-01",
            # 20 to 24 weeks -> arrives way after 2026-03-01!
            lead_times_weeks={"vendor_b": (20.0, 24.0)},
        )

        with patch("agents.product_discovery.agent.run_spec_compliance", side_effect=_fake_run_spec):
            out = run(inp)

        alt = out.result.alternatives[0]
        self.assertEqual(alt.timing_status, "late")
        self.assertGreater(alt.days_late, 0)
        self.assertEqual(alt.match, "partial")  # downgraded because it misses deadline!
        self.assertIsNone(out.result.recommended_product_id)
        self.assertTrue(out.needs_human)

    def test_empty_catalog_never_invents_products(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = run(
                Input(
                    spec_path="data/spec/spec.pdf",
                    catalog_dir=tmp,
                )
            )
        self.assertEqual(out.result.catalog_scanned, 0)
        self.assertEqual(out.result.alternatives, [])
        self.assertIsNone(out.result.recommended_product_id)
        self.assertTrue(out.needs_human)

    def test_verbatim_identity_extraction_on_real_oem_pdfs(self) -> None:
        abb_path = Path("data/datasheets/real/abb_reliagear_lv_sg.pdf")
        if abb_path.exists():
            mfr, model, evs = _extract_identity_from_doc(load(abb_path))
            self.assertIn("ReliaGear", model)
            self.assertEqual(evs[0].page, 1)


    def test_real_oem_pdfs_name_the_maker_even_when_page_1_does_not(self) -> None:
        siemens, abb = Path("data/datasheets/real/siemens_wl.pdf"), Path("data/datasheets/real/abb_reliagear_lv_sg.pdf")
        if not (siemens.exists() and abb.exists()):
            self.skipTest("real datasheets not downloaded")
        mfr, model, evs = _extract_identity_from_doc(load(siemens))
        self.assertEqual((mfr, model), ("Siemens", "Type WL"))  # not the generic "POWER PRODUCT  Switchgear"
        mfr, model, evs = _extract_identity_from_doc(load(abb))
        self.assertEqual(mfr, "ABB")
        self.assertEqual([e.page for e in evs], [1, 3])  # model line on page 1, ABB first named on page 3
        self.assertIn("ABB", evs[1].quote)

    def test_family_names_match_whole_words_and_generic_lines_come_last(self) -> None:
        doc = Document("x", Path("x.pdf"), ["Low-Voltage Switchgear Catalog\nBowl mounting kit\nMagnum DS breakers"])
        self.assertEqual(_extract_identity_from_doc(doc)[1], "Magnum DS breakers")  # not "Bowl", not the generic line
        doc = Document("x", Path("x.pdf"), ["NEMA Type 1 enclosure\nGeneral information"])
        mfr, model, evs = _extract_identity_from_doc(doc)
        self.assertEqual((mfr, model, evs), ("Unknown (see datasheet)", "Not stated (see datasheet)", []))

    def test_late_search_needs_a_known_on_time_lead_time_for_a_full_match(self) -> None:
        def _fake_run_spec(spec_inp):
            return _fake_spec_output(spec_inp.vendor_id, "passes", 14, 0, 0, 0)

        base = dict(spec_path="data/spec/spec.pdf", catalog_paths=["data/datasheets/vendor_b.pdf"],
                    order_date="2026-01-01", need_by_date="2026-07-01")
        cases = {"unknown": {}, "at_risk": {"vendor_b": (24.0, 30.0)}, "on_time": {"vendor_b": (10.0, 12.0)}}
        for timing, leads in cases.items():
            with self.subTest(timing=timing), patch("agents.product_discovery.agent.run_spec_compliance", side_effect=_fake_run_spec):
                out = run(Input(reason="both", lead_times_weeks=leads, **base))
                alt = out.result.alternatives[0]
                self.assertEqual(alt.timing_status, timing)
                self.assertEqual(alt.match, "full" if timing == "on_time" else "partial")
                self.assertEqual(out.needs_human, timing != "on_time")
        with patch("agents.product_discovery.agent.run_spec_compliance", side_effect=_fake_run_spec):
            alt = run(Input(reason="too_late", **base)).result.alternatives[0]
        self.assertIn("delivery_timing (lead time unknown)", alt.gaps)
        with patch("agents.product_discovery.agent.run_spec_compliance", side_effect=_fake_run_spec):
            alt = run(Input(reason="failed_spec", **base)).result.alternatives[0]
        self.assertEqual(alt.match, "full")  # a spec search doesn't need lead times

    def test_one_failed_spec_check_does_not_stop_the_others(self) -> None:
        def _fake_run_spec(spec_inp):
            if spec_inp.vendor_id == "vendor_c":
                raise RuntimeError("429 quota exceeded")
            return _fake_spec_output(spec_inp.vendor_id, "passes", 14, 0, 0, 0)

        inp = Input(spec_path="data/spec/spec.pdf",
                    catalog_paths=["data/datasheets/vendor_b.pdf", "data/datasheets/vendor_c.pdf"])
        with patch("agents.product_discovery.agent.run_spec_compliance", side_effect=_fake_run_spec):
            out = run(inp)
        self.assertEqual([a.product_id for a in out.result.alternatives], ["vendor_b"])
        self.assertEqual(out.result.candidates_verified, 1)
        self.assertEqual(out.result.recommended_product_id, "vendor_b")
        self.assertTrue(out.needs_human)
        self.assertIn("vendor_c.pdf: RuntimeError: 429 quota exceeded", out.result.summary)
        self.assertIn("could not be checked", out.human_reason)


if __name__ == "__main__":
    unittest.main()
