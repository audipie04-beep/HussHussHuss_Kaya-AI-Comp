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

from agents.product_discovery.agent import Input, _equivalence_tiers, _extract_identity_from_doc, run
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


def _f(topic: str, status: str, quote: str | None = None, doc_id: str = "vendor_b", needs_human: bool = False) -> Finding:
    evidence = [Evidence(doc_id=doc_id, file=f"{doc_id}.pdf", page=1, quote=quote, verified=True)] if quote else []
    return Finding(finding_id="F-001", topic=topic, status=status, expected="x",
                   found=None if status == "missing" else "y", explanation="", confidence=0.9,
                   needs_human=needs_human or status in ("missing", "unclear"), evidence=evidence)


def _output_with(findings: list[Finding], verdict: str, vendor_id: str = "vendor_b"):
    out = _fake_spec_output(vendor_id, verdict, 0, 0, 0, 0)
    out.findings = findings
    for status in ("complies", "deviates", "missing", "unclear"):
        setattr(out.result, status, sum(f.status == status for f in findings))
    return out


def _spec_pdf(path: Path, lines: str) -> str:
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((50, 72), lines, fontsize=11)
    doc.save(str(path))
    doc.close()
    return str(path)


class EquivalenceAndSignoffTests(unittest.TestCase):
    """Equivalence by tier, and the "or approved equal" sign-off flag. Each has a clean case."""

    def _run(self, findings: list[Finding], verdict: str, spec_path: str = "data/spec/spec.pdf"):
        inp = Input(spec_path=spec_path, catalog_paths=["data/datasheets/vendor_b.pdf"], max_candidates=1)
        with patch("agents.product_discovery.agent.run_spec_compliance",
                   side_effect=lambda spec_inp: _output_with(findings, verdict, spec_inp.vendor_id)):
            return run(inp)

    def test_findings_are_grouped_into_tiers_with_status_and_quotes(self) -> None:
        out = self._run([
            _f("system_voltage", "complies", "480Y/277V"),
            _f("main_bus_ampacity", "complies", "2000A"),
            _f("circuit_breaker_standard", "deviates", "IEC 60947-2"),  # a standard, not an electrical topic
            _f("ul_standard", "complies", "UL 1558"),
            _f("enclosure_rating", "missing"),
            _f("metering_communications", "unclear", "Modbus optional"),
            _f("warranty", "complies", "5-year warranty"),
        ], "fails")
        tiers = {t.tier: t for t in out.result.alternatives[0].tiers}
        self.assertEqual(list(tiers), ["electrical", "standards", "physical", "compatibility", "other"])
        self.assertEqual({k: t.status for k, t in tiers.items()}, {
            "electrical": "equivalent", "standards": "not_equivalent", "physical": "unconfirmed",
            "compatibility": "unconfirmed", "other": "equivalent"})
        # Worst finding first, with its quote.
        self.assertEqual(tiers["standards"].topics[0], "circuit_breaker_standard (deviates)")
        self.assertEqual(tiers["standards"].evidence[0].quote, "IEC 60947-2")
        self.assertEqual(tiers["physical"].evidence, [])  # missing, and no quote at all
        self.assertIn("standards not equivalent", out.result.alternatives[0].explanation)

    def test_clean_tiers_and_unconfirmed_deviation(self) -> None:
        out = self._run([_f("system_voltage", "complies", "480Y/277V"),
                         _f("ul_standard", "deviates", "UL 891", needs_human=True)], "needs_review")
        tiers = {t.tier: t.status for t in out.result.alternatives[0].tiers}
        # A deviation a person still has to confirm is "unconfirmed", not "not equivalent".
        self.assertEqual(tiers, {"electrical": "equivalent", "standards": "unconfirmed", "physical": "not_checked",
                                 "compatibility": "not_checked", "other": "not_checked"})

    def test_missing_item_cites_the_spec_and_flagged_complies_is_labeled(self) -> None:
        missing = _f("warranty", "missing", "makes no warranties")
        missing.evidence.insert(0, Evidence(doc_id="spec", file="spec.pdf", page=2, quote="5-year warranty",
                                            verified=True))
        tiers = {t.tier: t for t in _equivalence_tiers([missing, _f("ul_standard", "complies", "UL 1558",
                                                                   needs_human=True)], "vendor_b")}
        self.assertEqual([e.quote for e in tiers["other"].evidence], ["5-year warranty"])
        self.assertEqual(tiers["standards"].topics, ["ul_standard (complies, a person to check)"])
        self.assertEqual(tiers["standards"].status, "unconfirmed")

    def test_a_quote_shared_by_two_topics_is_listed_once(self) -> None:
        line = "Listed to UL 1558 and ANSI C37.20.1."
        out = self._run([_f("ul_standard", "missing"), _f("ansi_standard", "missing")], "needs_review")
        for f in out.result.alternatives[0].tiers:
            self.assertEqual(len(f.evidence), len({(e.doc_id, e.page, e.quote) for e in f.evidence}))
        tiers = {t.tier: t for t in _equivalence_tiers([
            _f("ul_standard", "missing", line, doc_id="spec"), _f("ansi_standard", "missing", line, doc_id="spec")],
            "vendor_b")}
        self.assertEqual([e.quote for e in tiers["standards"].evidence], [line])

    def test_offered_alternative_needs_engineer_signoff_without_a_handoff(self) -> None:
        out = self._run([_f("system_voltage", "complies", "480Y/277V")], "passes")
        self.assertEqual(out.result.recommended_product_id, "vendor_b")
        self.assertTrue(out.result.requires_engineer_signoff)
        self.assertEqual(out.result.substitution_clause, "not_stated")  # the project spec says nothing
        self.assertIsNone(out.result.substitution_evidence)
        self.assertIn("engineer of record", out.result.summary)
        self.assertFalse(out.needs_human)  # a flag for the buyer, not a hand-off

    def test_no_alternative_offered_needs_no_signoff(self) -> None:
        out = self._run([_f("ul_standard", "deviates", "UL 891"), _f("system_voltage", "deviates", "600V")], "fails")
        self.assertEqual(out.result.no_matches, 1)
        self.assertFalse(out.result.requires_engineer_signoff)
        self.assertNotIn("engineer of record", out.result.summary)

    def test_spec_substitution_clause_is_quoted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for line, clause, needs_human in (
                ("Switchgear: Siemens WL or approved equal, 480V.", "or_equal", False),
                ("Switchgear: Siemens WL. No substitutions will be accepted.", "not_allowed", True),
            ):
                with self.subTest(clause=clause):
                    spec = _spec_pdf(Path(tmp) / f"{clause}.pdf", f"SECTION 26 23 00\n{line}\n")
                    out = self._run([_f("system_voltage", "complies", "480Y/277V")], "passes", spec)
                    self.assertEqual(out.result.substitution_clause, clause)
                    self.assertEqual(out.result.substitution_evidence.quote, line)
                    self.assertTrue(out.result.substitution_evidence.verified)
                    self.assertIn(line, out.result.summary)
                    self.assertEqual(out.needs_human, needs_human)


def _pdf(path: Path, pages: list[str]) -> Path:
    import pymupdf

    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_text((50, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


class ReviewFixTests(unittest.TestCase):
    """Regression tests for the review findings. Each fix has a case it must catch and a clean case it must leave alone."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, fake, **kw):
        with patch("agents.product_discovery.agent.run_spec_compliance", side_effect=fake):
            return run(Input(spec_path="data/spec/spec.pdf", **kw))

    # --- 7. almost nothing complying is no match ---

    def test_candidate_with_almost_nothing_complying_is_not_a_match(self) -> None:
        out = self._run(lambda s: _fake_spec_output(s.vendor_id, "needs_review", 0, 0, 14, 0),
                        catalog_paths=["data/datasheets/vendor_c.pdf"])
        self.assertEqual(out.result.alternatives[0].match, "none")
        self.assertEqual(out.result.partial_matches, 0)
        self.assertFalse(out.result.requires_engineer_signoff)
        # Clean case: mostly compliant, a few open questions -> still a partial match.
        out = self._run(lambda s: _fake_spec_output(s.vendor_id, "needs_review", 12, 0, 1, 1),
                        catalog_paths=["data/datasheets/vendor_c.pdf"])
        self.assertEqual(out.result.alternatives[0].match, "partial")

    # --- 8. a known-late candidate is not a full match ---

    def test_known_late_candidate_is_not_full_even_for_a_spec_search(self) -> None:
        base = dict(reason="failed_spec", catalog_paths=["data/datasheets/vendor_b.pdf"], order_date="2027-01-01",
                    need_by_date="2027-03-01")
        passes = lambda s: _fake_spec_output(s.vendor_id, "passes", 14, 0, 0, 0)  # noqa: E731
        out = self._run(passes, lead_times_weeks={"vendor_b": (18.0, 18.0)}, **base)
        alt = out.result.alternatives[0]
        self.assertEqual((alt.timing_status, alt.match), ("late", "partial"))
        self.assertIsNone(out.result.recommended_product_id)
        self.assertTrue(out.needs_human)
        # Clean case: known to arrive on time -> still the recommended full match.
        out = self._run(passes, lead_times_weeks={"vendor_b": (4.0, 6.0)}, **base)
        self.assertEqual((out.result.alternatives[0].match, out.result.recommended_product_id), ("full", "vendor_b"))

    # --- 9. "greater than or equal to" is not a substitution clause ---

    def test_comparison_wording_is_not_an_or_equal_clause(self) -> None:
        from agents.product_discovery.agent import _substitution_clause

        cases = {
            "Short-Circuit Rating: greater than or equal to 65 kA RMS symmetrical.": "not_stated",
            "Bus bracing shall be less than or equal to the available fault current.": "not_stated",
            "Switchgear: Siemens WL or equal.": "or_equal",
            "Switchgear: Siemens WL or approved equal.": "or_equal",
            "Substitutions are permitted with written approval.": "or_equal",
        }
        for line, clause in cases.items():
            with self.subTest(line=line):
                spec = load(_pdf(self.root / "spec.pdf", [f"SECTION 26 23 00\n{line}\n"]))
                self.assertEqual(_substitution_clause(spec)[0], clause)

    # --- 10. an unreadable or scanned PDF is skipped and reported ---

    def test_unreadable_and_scanned_pdfs_are_skipped_and_reported(self) -> None:
        cat = self.root / "catalog"
        _pdf(cat / "good.pdf", ["Crestline Power MODEL CLP-1 low-voltage switchgear 480V\n"])
        (cat / "broken.pdf").write_bytes(b"")
        _pdf(cat / "scanned.pdf", [""])  # a page with no text layer
        out = self._run(lambda s: _fake_spec_output(s.vendor_id, "passes", 14, 0, 0, 0), catalog_dir=str(cat))
        self.assertEqual([a.product_id for a in out.result.alternatives], ["good"])  # the good one is still checked
        self.assertEqual(out.result.recommended_product_id, "good")
        self.assertEqual(len(out.result.skipped_files), 2)
        self.assertTrue(any(s.startswith("broken.pdf: unreadable") for s in out.result.skipped_files))
        self.assertTrue(any(s.startswith("scanned.pdf: no text layer") for s in out.result.skipped_files))
        self.assertIn("2 catalog file(s) skipped", out.result.summary)
        self.assertTrue(out.needs_human)
        self.assertIn("could not be read", out.human_reason)

    # --- 11. each catalog file has a unique id ---

    def test_same_file_name_in_two_folders_gets_unique_ids(self) -> None:
        cat = self.root / "catalog"
        lines = {"abb": "ABB MODEL RG-2000 low-voltage switchgear 480V", "siemens": "Siemens MODEL WL-2000 switchgear 480V"}
        for folder, line in lines.items():
            _pdf(cat / folder / "datasheet.pdf", [line + "\n"])

        def fake(spec_inp):
            out = _fake_spec_output(spec_inp.vendor_id, "passes", 14, 0, 0, 0)
            # The spec check names the datasheet by its file name ("datasheet"), as Expert 1 does.
            folder = Path(spec_inp.product_paths[0]).parent.name
            out.findings[0].evidence = [Evidence(doc_id="datasheet", file="datasheet.pdf", page=1, quote=lines[folder],
                                                 verified=True)]
            return out

        out = self._run(fake, catalog_dir=str(cat), max_candidates=2)
        alts = {a.product_id: a for a in out.result.alternatives}
        self.assertEqual(set(alts), {"abb_datasheet", "siemens_datasheet"})
        for product_id, alt in alts.items():
            self.assertTrue(all(e.verified for e in alt.evidence), product_id)  # verified against its own file
            self.assertTrue(all(e.doc_id == product_id for e in alt.evidence), product_id)
        self.assertEqual(len({f.topic for f in out.findings}), 2)
        # Clean case: a file name used once keeps its plain id (lead times are keyed by it).
        out = self._run(lambda s: _fake_spec_output(s.vendor_id, "passes", 14, 0, 0, 0),
                        catalog_paths=["data/datasheets/vendor_b.pdf"])
        self.assertEqual(out.result.alternatives[0].product_id, "vendor_b")

    # --- 12. shortlisting a catalog doesn't load every file in full ---

    def test_only_shortlisted_datasheets_are_loaded_in_full(self) -> None:
        import agents.product_discovery.agent as pd

        with patch.object(pd, "load", side_effect=pd.load) as full_load:
            out = self._run(lambda s: _fake_spec_output(s.vendor_id, "passes", 14, 0, 0, 0), max_candidates=1,
                            catalog_paths=["data/datasheets/vendor_a.pdf", "data/datasheets/vendor_b.pdf",
                                           "data/datasheets/vendor_c.pdf"])
        self.assertEqual(out.result.catalog_scanned, 3)
        self.assertEqual(out.result.candidates_verified, 1)
        self.assertEqual(full_load.call_count, 2)  # the spec and the one shortlisted datasheet, not all three


if __name__ == "__main__":
    unittest.main()
