"""Offline unit and integration tests for Spec Compliance Checker.

Uses real PDFs generated via PyMuPDF and mocked LLM replies so every guardrail,
gap-list builder, visual proof highlighter, and accuracy scorecard can be tested
deterministically without spending API credits.

Run: .venv/bin/python -m unittest discover -s agents/spec_compliance/tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from agents.spec_compliance.agent import (
    Contradiction,
    Input,
    RepairReply,
    Reply,
    SpecRequirement,
    SpecRequirementList,
    build_gaps,
    compute_verdict,
    format_doc_for_prompt,
    post_process_findings,
    run,
    verify_contradictions,
)
from agents.spec_compliance.eval import EvalCase, score_output, summarize_scores
from shared.documents import load
from shared.llm import LLMResult
from shared.schemas import Evidence, Finding


def _make_pdf(path: Path, pages: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((50, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


SPEC_PAGES = [
    (
        "SECTION 26 23 00 - LOW-VOLTAGE SWITCHGEAR (SWGR-480V-01)\n"
        "1.1 SYSTEM VOLTAGE: 480Y/277V, 3-phase, 4-wire, 60 Hz.\n"
        "1.2 MAIN BUS RATING: 2000A continuous, silver-plated copper bus bars.\n"
        "1.3 SHORT-CIRCUIT RATING: Minimum 65 kA RMS symmetrical at 480V.\n"
        "1.4 STANDARDS: Listed to UL 1558 and ANSI C37.20.1.\n"
    ),
    (
        "1.5 ENCLOSURE: NEMA 1 indoor ventilated steel enclosure.\n"
        "1.6 ARC-FLASH: Energy-reducing maintenance switch (ERMS) required on main breaker.\n"
        "1.7 WARRANTY: Manufacturer shall provide a minimum 5-year parts and labor warranty.\n"
        "1.8 SEISMIC: Certified to IBC Seismic Design Category D.\n"
    ),
]

VENDOR_A_FAILING_PAGES = [
    (
        "VENDOR A - POWERGUARD 480V SWITCHGEAR SUBMITTAL\n"
        "Rated Voltage: 480Y/277V, 3-phase, 4-wire, 60 Hz.\n"
        "Main Bus: 2000A continuous, tin-plated aluminum bus bars.\n"
        "Short-Circuit Interrupting Rating: 65,000 A RMS symmetrical at 480V.\n"
        "Certifications: UL 1558 and ANSI C37.20.1 listed.\n"
    ),
    (
        "Enclosure Type: NEMA 1 indoor enclosure.\n"
        "Arc-Flash Maintenance Switch: Optional, consult factory for pricing.\n"
        "Standard Warranty: 3-year limited manufacturer warranty.\n"
    ),
]


class SpecComplianceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.spec_pdf = _make_pdf(self.root / "SPEC-01.pdf", SPEC_PAGES)
        self.vendor_a_pdf = _make_pdf(self.root / "DS-VA-01.pdf", VENDOR_A_FAILING_PAGES)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_guardrails_missing_forces_null_and_unverified_flags_human(self) -> None:
        spec_doc = load(self.spec_pdf)
        vendor_doc = load(self.vendor_a_pdf)

        findings = [
            # Missing finding where model wrongly guessed a value -> must be forced to None.
            Finding(
                finding_id="F-001",
                topic="seismic",
                status="missing",
                expected="IBC Seismic Design Category D",
                found="Probably Category D",
                explanation="Seismic rating not mentioned in datasheet.",
                confidence=0.88,
                needs_human=False,
                evidence=[
                    Evidence(
                        doc_id="SPEC-01",
                        file="SPEC-01.pdf",
                        page=2,
                        quote="Certified to IBC Seismic Design Category D.",
                    )
                ],
            ),
            # Complies finding with a fabricated supplier quote -> must be flagged for human.
            Finding(
                finding_id="F-002",
                topic="warranty",
                status="complies",
                expected="5-year warranty",
                found="5-year warranty",
                explanation="Vendor provides 5-year warranty.",
                confidence=0.95,
                needs_human=False,
                evidence=[
                    Evidence(
                        doc_id="SPEC-01",
                        file="SPEC-01.pdf",
                        page=2,
                        quote="minimum 5-year parts and labor warranty.",
                    ),
                    Evidence(
                        doc_id="DS-VA-01",
                        file="DS-VA-01.pdf",
                        page=2,
                        quote="5-year gold plated platinum warranty included.",
                    ),
                ],
            ),
            # Complies finding missing supplier-side quote altogether -> must be flagged for human.
            Finding(
                finding_id="F-003",
                topic="enclosure",
                status="complies",
                expected="NEMA 1",
                found="NEMA 1",
                explanation="Matches NEMA 1.",
                confidence=0.92,
                needs_human=False,
                evidence=[
                    Evidence(
                        doc_id="SPEC-01",
                        file="SPEC-01.pdf",
                        page=2,
                        quote="NEMA 1 indoor ventilated steel enclosure.",
                    )
                ],
            ),
        ]

        processed = post_process_findings(findings, spec_doc, [vendor_doc])

        self.assertIsNone(processed[0].found)
        self.assertTrue(processed[0].evidence[0].verified)

        self.assertFalse(processed[1].evidence[1].verified)
        self.assertTrue(processed[1].needs_human)
        self.assertLessEqual(processed[1].confidence, 0.3)

        self.assertTrue(processed[2].needs_human)
        self.assertLessEqual(processed[2].confidence, 0.3)
        self.assertIn("missing verified supplier quote", processed[2].explanation)

    def test_full_two_pass_run_with_gaps_visual_proof_and_scorecard(self) -> None:
        mock_reqs = SpecRequirementList(
            requirements=[
                SpecRequirement(
                    req_id="R-001",
                    topic="short_circuit_rating",
                    expected="65 kA RMS symmetrical at 480V",
                    spec_page=1,
                    spec_quote="Minimum 65 kA RMS symmetrical at 480V.",
                ),
                SpecRequirement(
                    req_id="R-002",
                    topic="warranty",
                    expected="5-year parts and labor warranty",
                    spec_page=2,
                    spec_quote="minimum 5-year parts and labor warranty.",
                ),
                SpecRequirement(
                    req_id="R-003",
                    topic="arc_flash_switch",
                    expected="Energy-reducing maintenance switch (ERMS) required",
                    spec_page=2,
                    spec_quote="Energy-reducing maintenance switch (ERMS) required on main breaker.",
                ),
                SpecRequirement(
                    req_id="R-004",
                    topic="seismic",
                    expected="IBC Seismic Design Category D",
                    spec_page=2,
                    spec_quote="Certified to IBC Seismic Design Category D.",
                ),
            ]
        )
        mock_reply = Reply(
            findings=[
                Finding(
                    finding_id="F-001",
                    topic="short_circuit_rating",
                    status="complies",
                    expected="65 kA RMS symmetrical at 480V",
                    found="65,000 A RMS symmetrical at 480V",
                    explanation="65,000 A equals 65 kA, meeting the spec requirement.",
                    confidence=0.97,
                    needs_human=False,
                    evidence=[
                        Evidence(
                            doc_id="SPEC-01",
                            file="SPEC-01.pdf",
                            page=1,
                            quote="Minimum 65 kA RMS symmetrical at 480V.",
                        ),
                        Evidence(
                            doc_id="DS-VA-01",
                            file="DS-VA-01.pdf",
                            page=1,
                            quote="65,000 A RMS symmetrical at 480V.",
                        ),
                    ],
                ),
                Finding(
                    finding_id="F-002",
                    topic="warranty",
                    status="deviates",
                    expected="5 years",
                    found="3 years",
                    explanation="Spec requires 5-year warranty; Vendor A offers 3-year limited warranty.",
                    confidence=0.96,
                    needs_human=False,
                    evidence=[
                        Evidence(
                            doc_id="SPEC-01",
                            file="SPEC-01.pdf",
                            page=2,
                            quote="minimum 5-year parts and labor warranty.",
                        ),
                        Evidence(
                            doc_id="DS-VA-01",
                            file="DS-VA-01.pdf",
                            page=2,
                            quote="3-year limited manufacturer warranty.",
                        ),
                    ],
                ),
                Finding(
                    finding_id="F-003",
                    topic="arc_flash_switch",
                    status="unclear",
                    expected="ERMS required on main breaker",
                    found="Optional, consult factory",
                    explanation="Vendor lists ERMS as optional rather than included.",
                    confidence=0.55,
                    needs_human=True,
                    evidence=[
                        Evidence(
                            doc_id="SPEC-01",
                            file="SPEC-01.pdf",
                            page=2,
                            quote="Energy-reducing maintenance switch (ERMS) required on main breaker.",
                        ),
                        Evidence(
                            doc_id="DS-VA-01",
                            file="DS-VA-01.pdf",
                            page=2,
                            quote="Optional, consult factory for pricing.",
                        ),
                    ],
                ),
                Finding(
                    finding_id="F-004",
                    topic="seismic",
                    status="missing",
                    expected="IBC Seismic Design Category D",
                    found=None,
                    explanation="Vendor datasheet does not state any seismic certification.",
                    confidence=0.91,
                    needs_human=False,
                    evidence=[
                        Evidence(
                            doc_id="SPEC-01",
                            file="SPEC-01.pdf",
                            page=2,
                            quote="Certified to IBC Seismic Design Category D.",
                        )
                    ],
                ),
            ]
        )

        side_effects = [
            LLMResult(parsed=mock_reqs, model="mock-model", cost_usd=0.01, seconds=0.4),
            LLMResult(parsed=mock_reply, model="mock-model", cost_usd=0.02, seconds=0.6),
        ]

        highlight_dir = self.root / "proofs"
        inp = Input(
            project_id="alpha",
            item_id="SWGR-480V-01",
            vendor_id="V-A",
            spec_path=str(self.spec_pdf),
            product_paths=[str(self.vendor_a_pdf)],
            two_pass=True,
            highlight_dir=str(highlight_dir),
        )

        with patch("agents.spec_compliance.agent.ask_structured", side_effect=side_effects):
            output = run(inp)

        self.assertEqual(output.agent, "spec_compliance")
        self.assertEqual(output.result.verdict, "fails")
        self.assertEqual(output.result.complies, 1)
        self.assertEqual(output.result.deviates, 1)
        self.assertEqual(output.result.unclear, 1)
        self.assertEqual(output.result.missing, 1)
        self.assertTrue(output.needs_human)
        self.assertAlmostEqual(output.cost_usd, 0.03, places=4)

        # Gaps list for Expert 5: seismic (blocking) comes before arc_flash_switch (important).
        self.assertEqual(len(output.result.gaps), 2)
        self.assertEqual(output.result.gaps[0].topic, "seismic")
        self.assertEqual(output.result.gaps[0].priority, "blocking")
        self.assertEqual(output.result.gaps[1].topic, "arc_flash_switch")
        self.assertEqual(output.result.gaps[1].priority, "important")

        # Visual proof PNGs + HTML report rendered.
        self.assertGreaterEqual(len(output.result.visual_proofs), 4)
        self.assertTrue((highlight_dir / "report.html").exists())
        for ref in output.result.visual_proofs:
            self.assertTrue(Path(ref.image_path).exists())

        # Scorecard evaluator check.
        case = EvalCase(
            case_id="TC-001",
            input=inp,
            expected_verdict="fails",
            expected_topics={
                "short_circuit_rating": "complies",
                "warranty": "deviates",
                "arc_flash_switch": "unclear",
                "seismic": "missing",
            },
        )
        score = score_output(output, case)
        card = summarize_scores([score])
        self.assertEqual(card.verdict_accuracy, 1.0)
        self.assertEqual(card.topic_accuracy, 1.0)
        self.assertEqual(card.total_unverified_quotes, 0)
        self.assertIn("1/1 (100%)", card.to_markdown())

    def test_compute_verdict_passes_and_needs_review(self) -> None:
        passing = [
            Finding(
                finding_id="F-001",
                topic="voltage",
                status="complies",
                expected="480V",
                found="480V",
                explanation="Matches.",
                confidence=0.95,
                needs_human=False,
                evidence=[],
            )
        ]
        _, verdict, _ = compute_verdict(passing)
        self.assertEqual(verdict, "passes")

        gaps = build_gaps(passing, "V-B", "SPEC-01")
        self.assertEqual(gaps, [])

        _, empty_verdict, _ = compute_verdict([])
        self.assertEqual(empty_verdict, "needs_review")

    def test_large_real_catalog_page_filter_and_tables(self) -> None:
        siemens_path = Path("data/datasheets/real/siemens_wl.pdf")
        if not siemens_path.exists():
            self.skipTest("Real Siemens PDF not present")
        doc = load(siemens_path)
        self.assertGreater(len(doc.pages), 20)
        formatted = format_doc_for_prompt(doc, "480V 2000A copper bus UL 1558 ANSI C37.20.1 NEMA 1 65 kA", max_pages=10)
        self.assertEqual(formatted.count("<page number="), 10)
        self.assertIn('total_pages="46"', formatted)

        from agents.spec_compliance.pdf_tables import extract_page_tables

        tables = extract_page_tables(siemens_path, [12])
        self.assertIn(12, tables)
        joined = "\n".join(tables[12])
        self.assertIn("Frame Size II", joined)
        self.assertIn("2000", joined)
        self.assertIn("| --- |", joined)

    def test_quote_self_repair_recovers_paraphrased_quote(self) -> None:
        # Initial single-pass reply has a paraphrased supplier quote that fails verification.
        bad_reply = Reply(
            findings=[
                Finding(
                    finding_id="F-001",
                    topic="warranty",
                    status="deviates",
                    expected="5 years",
                    found="3 years",
                    explanation="Vendor only gives 3 years.",
                    confidence=0.95,
                    needs_human=False,
                    evidence=[
                        Evidence(
                            doc_id="SPEC-01",
                            file="SPEC-01.pdf",
                            page=2,
                            quote="minimum 5-year parts and labor warranty.",
                        ),
                        Evidence(
                            doc_id="DS-VA-01",
                            file="DS-VA-01.pdf",
                            page=2,
                            quote="Vendor gives a three yr standard warranty.",  # paraphrased!
                        ),
                    ],
                )
            ]
        )
        repaired_reply = RepairReply(
            findings=[
                Finding(
                    finding_id="F-001",
                    topic="warranty",
                    status="deviates",
                    expected="5 years",
                    found="3 years",
                    explanation="Spec requires 5 years; vendor offers 3-year limited warranty.",
                    confidence=0.96,
                    needs_human=False,
                    evidence=[
                        Evidence(
                            doc_id="SPEC-01",
                            file="SPEC-01.pdf",
                            page=2,
                            quote="minimum 5-year parts and labor warranty.",
                        ),
                        Evidence(
                            doc_id="DS-VA-01",
                            file="DS-VA-01.pdf",
                            page=2,
                            quote="3-year limited manufacturer warranty.",  # exact verbatim!
                        ),
                    ],
                )
            ]
        )

        inp = Input(
            project_id="alpha",
            item_id="SWGR-480V-01",
            vendor_id="V-A",
            spec_path=str(self.spec_pdf),
            product_paths=[str(self.vendor_a_pdf)],
            two_pass=False,
            enable_self_repair=True,
        )
        side_effects = [
            LLMResult(parsed=bad_reply, model="mock-model", cost_usd=0.01, seconds=0.3),
            LLMResult(parsed=repaired_reply, model="mock-model", cost_usd=0.005, seconds=0.2),
        ]
        with patch("agents.spec_compliance.agent.ask_structured", side_effect=side_effects):
            output = run(inp)

        self.assertEqual(output.result.repairs_attempted, 1)
        self.assertEqual(output.result.repairs_succeeded, 1)
        self.assertTrue(all(ev.verified for ev in output.findings[0].evidence))
        self.assertFalse(output.findings[0].needs_human)
        self.assertAlmostEqual(output.cost_usd, 0.015, places=4)

    def test_supplier_internal_contradiction_detected_and_escalated(self) -> None:
        brochure_pdf = _make_pdf(
            self.root / "DS-BROCHURE.pdf",
            ["VENDOR A MARKETING BROCHURE\nIncludes 5-year comprehensive warranty on all switchgear.\n"],
        )
        highlight_dir = self.root / "contradiction_proofs"

        reply_with_contradiction = Reply(
            findings=[
                Finding(
                    finding_id="F-001",
                    topic="warranty",
                    status="complies",
                    expected="5-year warranty",
                    found="5-year warranty",
                    explanation="Brochure claims 5-year warranty.",
                    confidence=0.9,
                    needs_human=False,
                    evidence=[
                        Evidence(
                            doc_id="SPEC-01",
                            file="SPEC-01.pdf",
                            page=2,
                            quote="minimum 5-year parts and labor warranty.",
                        ),
                        Evidence(
                            doc_id="DS-BROCHURE",
                            file="DS-BROCHURE.pdf",
                            page=1,
                            quote="Includes 5-year comprehensive warranty on all switchgear.",
                        ),
                    ],
                )
            ],
            contradictions=[
                Contradiction(
                    topic="warranty",
                    claim_a="5-year comprehensive warranty",
                    claim_b="3-year limited manufacturer warranty",
                    explanation="Marketing brochure claims 5-year warranty while submittal states 3-year limited warranty.",
                    evidence_a=Evidence(
                        doc_id="DS-BROCHURE",
                        file="DS-BROCHURE.pdf",
                        page=1,
                        quote="Includes 5-year comprehensive warranty on all switchgear.",
                    ),
                    evidence_b=Evidence(
                        doc_id="DS-VA-01",
                        file="DS-VA-01.pdf",
                        page=2,
                        quote="3-year limited manufacturer warranty.",
                    ),
                ),
                # Hallucinated contradiction must be rejected by verify_contradictions.
                Contradiction(
                    topic="voltage",
                    claim_a="480V",
                    claim_b="9999V",
                    explanation="Fake contradiction.",
                    evidence_a=Evidence(
                        doc_id="DS-VA-01",
                        file="DS-VA-01.pdf",
                        page=1,
                        quote="480Y/277V, 3-phase, 4-wire, 60 Hz.",
                    ),
                    evidence_b=Evidence(
                        doc_id="DS-VA-01",
                        file="DS-VA-01.pdf",
                        page=1,
                        quote="Totally fabricated 9999V claim.",
                    ),
                ),
            ],
        )

        inp = Input(
            project_id="alpha",
            item_id="SWGR-480V-01",
            vendor_id="V-A",
            spec_path=str(self.spec_pdf),
            product_paths=[str(brochure_pdf), str(self.vendor_a_pdf)],
            two_pass=False,
            enable_self_repair=True,
            highlight_dir=str(highlight_dir),
        )
        with patch(
            "agents.spec_compliance.agent.ask_structured",
            return_value=LLMResult(parsed=reply_with_contradiction, model="mock-model", cost_usd=0.01, seconds=0.3),
        ):
            output = run(inp)

        # Only the 1 verified contradiction survives; hallucinated one is dropped.
        self.assertEqual(len(output.result.contradictions), 1)
        self.assertTrue(output.result.contradictions[0].verified)
        # Matching warranty finding is escalated to unclear + needs_human + needs_review verdict.
        self.assertEqual(output.findings[0].status, "unclear")
        self.assertTrue(output.findings[0].needs_human)
        self.assertLessEqual(output.findings[0].confidence, 0.5)
        self.assertEqual(output.result.verdict, "needs_review")
        self.assertIn("SUPPLIER CONTRADICTION", (highlight_dir / "report.html").read_text(encoding="utf-8"))

    def test_conditional_optional_phrase_downgrades_complies_to_unclear(self) -> None:
        spec_doc = load(self.spec_pdf)
        vendor_doc = load(self.vendor_a_pdf)
        # Model naively marked "Optional, consult factory" as complies -> guardrail must catch it!
        findings = [
            Finding(
                finding_id="F-001",
                topic="arc_flash",
                status="complies",
                expected="Energy-reducing maintenance switch (ERMS) required on main breaker.",
                found="Optional, consult factory for pricing.",
                explanation="Supplier offers ERMS.",
                confidence=0.92,
                needs_human=False,
                evidence=[
                    Evidence(
                        doc_id="SPEC-01",
                        file="SPEC-01.pdf",
                        page=2,
                        quote="Energy-reducing maintenance switch (ERMS) required on main breaker.",
                    ),
                    Evidence(
                        doc_id="DS-VA-01",
                        file="DS-VA-01.pdf",
                        page=2,
                        quote="Optional, consult factory for pricing.",
                    ),
                ],
            )
        ]
        processed = post_process_findings(findings, spec_doc, [vendor_doc])
        self.assertEqual(processed[0].status, "unclear")
        self.assertTrue(processed[0].needs_human)
        self.assertLessEqual(processed[0].confidence, 0.6)
        self.assertIn("conditional", processed[0].explanation)

    def test_duplicate_doc_id_and_dropped_pass1_requirement_handled(self) -> None:
        # Two different folders with the exact same filename "submittal.pdf" must not collide.
        dir1 = self.root / "rev1"
        dir2 = self.root / "rev2"
        dir1.mkdir()
        dir2.mkdir()
        p1 = _make_pdf(dir1 / "submittal.pdf", ["Page 1 of rev1"])
        p2 = _make_pdf(dir2 / "submittal.pdf", ["Page 1 of rev2"])

        from agents.spec_compliance.agent import _ensure_all_requirements_covered, _load_unique_docs

        spec_doc, prod_docs = _load_unique_docs(str(self.spec_pdf), [str(p1), str(p2)])
        self.assertEqual([d.doc_id for d in prod_docs], ["submittal", "submittal_2"])

        # Pass 1 extracted 2 requirements, Pass 2 only evaluated 1 -> dropped one must be flagged!
        reqs = [
            SpecRequirement(req_id="R-001", topic="voltage", expected="480V", spec_page=1, spec_quote="480Y/277V"),
            SpecRequirement(req_id="R-002", topic="warranty", expected="5-year warranty", spec_page=2, spec_quote="minimum 5-year parts and labor warranty."),
        ]
        partial = [
            Finding(
                finding_id="F-001",
                topic="voltage",
                status="complies",
                expected="480V",
                found="480V",
                explanation="Matches.",
                confidence=0.95,
                needs_human=False,
                evidence=[],
            )
        ]
        covered = _ensure_all_requirements_covered(reqs, partial, spec_doc)
        self.assertEqual(len(covered), 2)
        self.assertEqual(covered[1].topic, "warranty")
        self.assertEqual(covered[1].status, "unclear")
        self.assertTrue(covered[1].needs_human)

    def test_unit_checker_safeguards(self) -> None:
        from agents.spec_compliance.unit_checker import check_finding_units, compare_verified_quotes

        # Clean unit conversions match accurately.
        self.assertEqual(
            compare_verified_quotes("system_voltage", ["480Y/277V"], ["0.48 kV"])[0],
            "math_complies",
        )
        self.assertEqual(
            compare_verified_quotes("short_circuit_rating", ["Minimum 65 kA"], ["65,000 A RMS"])[0],
            "math_complies",
        )
        self.assertEqual(
            compare_verified_quotes("warranty", ["5-year warranty"], ["60 months warranty"])[0],
            "math_complies",
        )
        self.assertEqual(
            compare_verified_quotes("warranty", ["5-year warranty"], ["36 months warranty"])[0],
            "math_deviates",
        )

        # Safeguard 2: ambiguous or unitless quotes return "unclear", never guess.
        self.assertEqual(
            compare_verified_quotes("system_voltage", ["480 V"], ["208 V or 480 V"])[0],
            "unclear",
        )
        self.assertEqual(
            compare_verified_quotes("short_circuit_rating", ["65"], ["65"])[0],
            "unclear",
        )

        # Safeguard 4: copper vs aluminum is text, not math -> untouched ("unclear").
        self.assertEqual(
            compare_verified_quotes("main_bus_material", ["copper bus bars"], ["aluminum bus bars"])[0],
            "unclear",
        )

        # Safeguard 1 (flag-only, NEVER approve): AI wrongly marked 3-year vs 5-year as "complies".
        f_bad_pass = Finding(
            finding_id="F-101",
            topic="warranty",
            status="complies",
            expected="5 years",
            found="5 years",  # LLM lied in summary, but verified quote says 3-year!
            explanation="Looks fine.",
            confidence=0.95,
            needs_human=False,
            evidence=[
                Evidence(doc_id="SPEC-01", file="spec.pdf", page=2, quote="minimum 5-year warranty", verified=True),
                Evidence(doc_id="DS-VA-01", file="va.pdf", page=2, quote="3-year limited warranty", verified=True),
            ],
        )
        flagged = check_finding_units(f_bad_pass, "SPEC-01", {"DS-VA-01"})
        self.assertTrue(flagged)
        self.assertTrue(f_bad_pass.needs_human)
        self.assertLessEqual(f_bad_pass.confidence, 0.5)
        self.assertIn("Unit check flag", f_bad_pass.explanation)

        # Safeguard 1 (NEVER flips deviates -> complies): AI marked 65,000 A vs 65 kA as "deviates".
        f_bad_fail = Finding(
            finding_id="F-102",
            topic="short_circuit_rating",
            status="deviates",
            expected="65 kA",
            found="65,000 A",
            explanation="Different units.",
            confidence=0.9,
            needs_human=False,
            evidence=[
                Evidence(doc_id="SPEC-01", file="spec.pdf", page=1, quote="Minimum 65 kA RMS", verified=True),
                Evidence(doc_id="DS-VA-01", file="va.pdf", page=1, quote="65,000 A RMS symmetrical", verified=True),
            ],
        )
        flagged2 = check_finding_units(f_bad_fail, "SPEC-01", {"DS-VA-01"})
        self.assertTrue(flagged2)
        self.assertEqual(f_bad_fail.status, "deviates")  # NEVER auto-flipped to complies!
        self.assertTrue(f_bad_fail.needs_human)  # Escalated to a human instead!

        # Safeguard 3: ignores unverified quotes.
        f_unverified = Finding(
            finding_id="F-103",
            topic="warranty",
            status="complies",
            expected="5 years",
            found="3 years",
            explanation="Unverified.",
            confidence=0.9,
            needs_human=False,
            evidence=[
                Evidence(doc_id="SPEC-01", file="spec.pdf", page=2, quote="5-year warranty", verified=True),
                Evidence(doc_id="DS-VA-01", file="va.pdf", page=2, quote="3-year warranty", verified=False),
            ],
        )
        self.assertFalse(check_finding_units(f_unverified, "SPEC-01", {"DS-VA-01"}))


    # --- Traps added in review: wrong model answers must never pass, fail a vendor, or reach a vendor email.

    def _finding(self, topic: str, status: str, spec_quote: str, supplier_quote: str | None, **kw) -> Finding:
        evidence = [Evidence(doc_id="SPEC-01", file="SPEC-01.pdf", page=1, quote=spec_quote)]
        if supplier_quote:
            evidence.append(Evidence(doc_id="DS-VA-01", file="DS-VA-01.pdf", page=1, quote=supplier_quote))
        return Finding(finding_id="F-001", topic=topic, status=status, explanation="model says so",
                       confidence=0.95, needs_human=False, evidence=evidence, **kw)

    def test_changed_number_in_quote_is_not_verified(self) -> None:
        # The datasheet says 42 kA; the model quotes "65 kA". A 90%-similar match must not count.
        vendor = _make_pdf(self.root / "DS-VA-01.pdf", ["Short-Circuit Rating: 42 kA RMS symmetrical at 480V.\n"])
        f = self._finding("short_circuit_rating", "complies", "Minimum 65 kA RMS symmetrical at 480V.",
                          "65 kA RMS symmetrical at 480V.")
        processed = post_process_findings([f], load(self.spec_pdf), [load(vendor)])
        self.assertFalse(processed[0].evidence[1].verified)
        self.assertTrue(processed[0].needs_human)
        self.assertEqual(compute_verdict(processed)[1], "needs_review")

    def test_unverified_deviation_does_not_fail_vendor(self) -> None:
        f = self._finding("main_bus_material", "deviates", "2000A continuous, silver-plated copper bus bars.",
                          "Main Bus: 2000A continuous, tin-plated copper-clad bus bars.")
        processed = post_process_findings([f], load(self.spec_pdf), [load(self.vendor_a_pdf)])
        self.assertTrue(processed[0].needs_human)
        self.assertEqual(compute_verdict(processed)[1], "needs_review")

    def test_conditional_word_elsewhere_on_quoted_line_is_caught(self) -> None:
        vendor = _make_pdf(self.root / "DS-VA-01.pdf", [
            "Communications: Digital meter included; Modbus TCP/IP available via optional module.\n"])
        f = self._finding("metering", "complies", "SECTION 26 23 00 - LOW-VOLTAGE SWITCHGEAR (SWGR-480V-01)",
                          "Communications: Digital meter included;")
        processed = post_process_findings([f], load(self.spec_pdf), [load(vendor)])
        self.assertEqual(processed[0].status, "unclear")

    def test_loosely_named_finding_does_not_hide_skipped_requirement(self) -> None:
        from agents.spec_compliance.agent import _ensure_all_requirements_covered

        req = SpecRequirement(req_id="R-001", topic="main_breaker_trip_unit", expected="LSIG trip unit",
                              spec_page=2, spec_quote="Energy-reducing maintenance switch (ERMS) required on main breaker.")
        breaker = Finding(finding_id="F-001", topic="breaker", status="complies", explanation="UL 1066",
                          confidence=0.9, evidence=[])
        covered = _ensure_all_requirements_covered([req], [breaker], load(self.spec_pdf))
        self.assertEqual([f.topic for f in covered], ["breaker", "main_breaker_trip_unit"])

    def test_vendor_question_quotes_only_verified_text(self) -> None:
        f = self._finding("warranty", "unclear", "Manufacturer shall provide a minimum 5-year parts and labor warranty.",
                          None, found="2-year warranty, labor excluded")
        processed = post_process_findings([f], load(self.spec_pdf), [load(self.vendor_a_pdf)])
        question = build_gaps(processed, "V-A", "SPEC-01")[0].question
        self.assertNotIn("2-year", question)
        self.assertIn("minimum 5-year parts and labor warranty", question)

    def test_pass2_reasks_once_for_skipped_requirements(self) -> None:
        reqs = SpecRequirementList(requirements=[
            SpecRequirement(req_id="R-001", topic="system_voltage", expected="480Y/277V", spec_page=1,
                            spec_quote="1.1 SYSTEM VOLTAGE: 480Y/277V, 3-phase, 4-wire, 60 Hz."),
            SpecRequirement(req_id="R-002", topic="warranty", expected="5-year", spec_page=2,
                            spec_quote="1.7 WARRANTY: Manufacturer shall provide a minimum 5-year parts and labor warranty."),
        ])

        def finding(topic: str, status: str, spec_q: str, supp_q: str) -> Finding:
            return Finding(finding_id="F-001", topic=topic, status=status, explanation="x", confidence=0.95,
                           evidence=[Evidence(doc_id="SPEC-01", file="SPEC-01.pdf", page=1, quote=spec_q),
                                     Evidence(doc_id="DS-VA-01", file="DS-VA-01.pdf", page=1, quote=supp_q)])

        first = Reply(findings=[finding("system_voltage", "complies", reqs.requirements[0].spec_quote,
                                        "Rated Voltage: 480Y/277V, 3-phase, 4-wire, 60 Hz.")])
        second = Reply(findings=[finding("warranty", "deviates", reqs.requirements[1].spec_quote,
                                         "Standard Warranty: 3-year limited manufacturer warranty.")])
        replies = iter([reqs, first, second])
        calls = []

        def fake_ask(system, prompt, schema, *args, **kwargs):
            calls.append(prompt)
            return LLMResult(parsed=next(replies), model="mock-model", cost_usd=0.0, seconds=0.0)

        inp = Input(item_id="SWGR-480V-01", vendor_id="V-A", spec_path=str(self.spec_pdf),
                    product_paths=[str(self.vendor_a_pdf)], enable_self_repair=False)
        with patch("agents.spec_compliance.agent.ask_structured", side_effect=fake_ask):
            output = run(inp)

        self.assertEqual(len(calls), 3)
        self.assertIn("Evaluate ONLY these requirements", calls[2])
        self.assertIn("R-002", calls[2])
        self.assertNotIn("R-001", calls[2])
        statuses = {f.topic: f.status for f in output.findings}
        self.assertEqual(statuses, {"system_voltage": "complies", "warranty": "deviates"})
        self.assertEqual(len({f.finding_id for f in output.findings}), 2)

    def test_optional_item_marked_deviates_becomes_unclear(self) -> None:
        # The model calls an optional ERMS a deviation; per the SYSTEM rules it is "unclear" (ask the
        # vendor), and must not fail the vendor on its own.
        f = self._finding("arc_flash", "deviates", "Energy-reducing maintenance switch (ERMS) required on main breaker.",
                          "Arc-Flash Maintenance Switch: Optional, consult factory for pricing.")
        processed = post_process_findings([f], load(self.spec_pdf), [load(self.vendor_a_pdf)])
        self.assertEqual(processed[0].status, "unclear")
        self.assertTrue(processed[0].needs_human)
        self.assertEqual(compute_verdict(processed)[1], "needs_review")

    # --- Traps from the independent review (each failed on the previous code).

    def _ev(self, doc: str, page: int, quote: str) -> Evidence:
        return Evidence(doc_id=doc, file=f"{doc}.pdf", page=page, quote=quote)

    def test_repair_cannot_flip_deviates_to_complies(self) -> None:
        spec_line = "1.2 MAIN BUS RATING: 2000A continuous, silver-plated copper bus bars."
        orig = Finding(finding_id="F-001", topic="main_bus_material", status="deviates", explanation="aluminum",
                       confidence=0.95, evidence=[self._ev("SPEC-01", 1, spec_line),
                                                  self._ev("DS-VA-01", 1, "Main Bus: 2000A continuous, tin-plated aluminum bus bars."),
                                                  self._ev("DS-VA-01", 1, "aluminium bus")])  # misspelled -> sent to repair
        repaired = Finding(finding_id="F-001", topic="main_bus_material", status="complies", explanation="ok",
                           confidence=0.95, evidence=[self._ev("SPEC-01", 1, spec_line),
                                                      self._ev("DS-VA-01", 1, "Main Bus: 2000A continuous")])
        inp = Input(item_id="SWGR-480V-01", vendor_id="V-A", spec_path=str(self.spec_pdf),
                    product_paths=[str(self.vendor_a_pdf)], two_pass=False)
        replies = [LLMResult(parsed=Reply(findings=[orig]), model="m", cost_usd=0, seconds=0),
                   LLMResult(parsed=RepairReply(findings=[repaired]), model="m", cost_usd=0, seconds=0)]
        with patch("agents.spec_compliance.agent.ask_structured", side_effect=replies):
            output = run(inp)
        self.assertNotEqual(output.result.verdict, "passes")
        self.assertNotEqual(output.findings[0].status, "complies")
        self.assertTrue(output.needs_human)

    def test_added_findings_get_unused_ids(self) -> None:
        from agents.spec_compliance.agent import _ensure_all_requirements_covered

        reqs = [SpecRequirement(req_id=f"R-00{i}", topic=t, expected="x", spec_page=2, spec_quote=q) for i, (t, q) in enumerate([
            ("arc_flash", "1.6 ARC-FLASH: Energy-reducing maintenance switch (ERMS) required on main breaker."),
            ("seismic", "1.8 SEISMIC: Certified to IBC Seismic Design Category D.")], start=1)]
        # The model numbered its findings after the requirements and skipped one (F-001, F-003).
        model = [Finding(finding_id=fid, topic=t, status="complies", explanation="x", confidence=0.9, evidence=[])
                 for fid, t in (("F-001", "arc_flash"), ("F-003", "warranty"))]
        out = _ensure_all_requirements_covered(reqs, model, load(self.spec_pdf))
        self.assertEqual(len({f.finding_id for f in out}), len(out))

    def test_quote_from_a_line_about_something_else_is_flagged(self) -> None:
        vendor = _make_pdf(self.root / "DS-VA-01.pdf", [
            "Main Breaker Protection: Electronic LSIG trip unit included on main breaker.\n"
            "Arc-Flash Maintenance Switch (ERMS): Optional accessory; consult factory.\n"])
        f = self._finding("arc_flash_maintenance_switch", "complies",
                          "1.6 ARC-FLASH: Energy-reducing maintenance switch (ERMS) required on main breaker.",
                          "included on main breaker")
        processed = post_process_findings([f], load(self.spec_pdf), [load(vendor)])
        self.assertTrue(processed[0].needs_human)
        self.assertNotEqual(compute_verdict(processed)[1], "passes")

    def test_more_conditional_wording_is_caught(self) -> None:
        spec_line = "1.6 ARC-FLASH: Energy-reducing maintenance switch (ERMS) required on main breaker."
        for wording in ("available as an option", "contact the factory", "price adder", "sold separately",
                        "not standard", "provided if specified", "consult  factory"):
            vendor = _make_pdf(self.root / "DS-VA-01.pdf", [f"Arc-Flash Maintenance Switch (ERMS): {wording}.\n"])
            f = self._finding("arc_flash", "complies", spec_line, f"Arc-Flash Maintenance Switch (ERMS): {wording}.",
                              expected="ERMS required (not optional)")
            processed = post_process_findings([f], load(self.spec_pdf), [load(vendor)])
            self.assertEqual(processed[0].status, "unclear", wording)

    def test_needs_review_always_asks_for_a_person(self) -> None:
        vendor = _make_pdf(self.root / "DS-VA-01.pdf", ["Rated Voltage: 480Y/277V, 3-phase, 4-wire, 60 Hz.\n"])
        reply = Reply(findings=[
            Finding(finding_id="F-001", topic="system_voltage", status="complies", explanation="x", confidence=0.95,
                    evidence=[self._ev("SPEC-01", 1, "1.1 SYSTEM VOLTAGE: 480Y/277V, 3-phase, 4-wire, 60 Hz."),
                              self._ev("DS-VA-01", 1, "Rated Voltage: 480Y/277V, 3-phase, 4-wire, 60 Hz.")]),
            Finding(finding_id="F-002", topic="warranty", status="missing", explanation="not stated", confidence=0.95,
                    evidence=[self._ev("SPEC-01", 2, "1.7 WARRANTY: Manufacturer shall provide a minimum 5-year parts and labor warranty.")]),
        ])
        inp = Input(item_id="SWGR-480V-01", vendor_id="V-A", spec_path=str(self.spec_pdf),
                    product_paths=[str(vendor)], two_pass=False)
        with patch("agents.spec_compliance.agent.ask_structured",
                   return_value=LLMResult(parsed=reply, model="m", cost_usd=0, seconds=0)):
            output = run(inp)
        self.assertEqual(output.result.verdict, "needs_review")
        self.assertTrue(output.needs_human)

    def test_same_value_written_two_ways_is_not_a_contradiction(self) -> None:
        vendor = _make_pdf(self.root / "DS-VA-01.pdf", ["Interrupting Rating: 65,000 A (65 kA) RMS symmetrical at 480V.\n"])
        c = Contradiction(topic="short_circuit", claim_a="65,000 A", claim_b="65 kA", explanation="x",
                          evidence_a=self._ev("DS-VA-01", 1, "65,000 A"), evidence_b=self._ev("DS-VA-01", 1, "(65 kA)"))
        self.assertEqual(verify_contradictions([c], [load(vendor)]), [])

    def test_unit_checker_reads_480_277v_and_skips_maximums(self) -> None:
        from agents.spec_compliance.unit_checker import compare_verified_quotes

        self.assertEqual(compare_verified_quotes("system_voltage", ["480Y/277V, 3-phase"], ["480/277V, 3-phase"])[0], "math_complies")
        self.assertEqual(compare_verified_quotes("lead_time", ["Lead time shall not exceed 6 months."], ["9 months"])[0], "unclear")

    def test_unit_checker_compares_every_exact_system_value(self) -> None:
        from agents.spec_compliance.unit_checker import compare_verified_quotes

        spec = ["System Voltage: 480Y/277V, 3-phase, 4-wire, 60 Hz solidly grounded."]
        same = ["Rated Voltage: 0.48 kV (480Y/277V), 3-phase, 4-wire, 60 Hz solidly grounded system."]
        self.assertEqual(compare_verified_quotes("system_voltage", spec, same)[0], "math_complies")
        for wrong in ("480Y/277V, 3-phase, 4-wire, 50 Hz.", "480Y/277V, 3-phase, 3-wire, 60 Hz."):
            self.assertEqual(compare_verified_quotes("system_voltage", spec, [wrong])[0], "math_deviates", wrong)
        # An interrupting rating at a higher voltage is not a deviation: only exact system values are compared.
        self.assertEqual(compare_verified_quotes("short_circuit_rating", ["Minimum 65 kA RMS symmetrical at 480V AC."],
                                                 ["65 kA RMS symmetrical at 600V AC."])[0], "math_complies")

    def test_scorer_matches_whole_topic_words(self) -> None:
        from agents.spec_compliance.eval import _matching

        def f(topic: str, status: str = "complies") -> Finding:
            return Finding(finding_id="F-1", topic=topic, status=status, explanation="x", confidence=0.9, evidence=[])

        found = [f("ul_standard"), f("ansi_standard"), f("main_bus_ampacity"), f("busway_rating", "deviates")]
        self.assertEqual([x.topic for x in _matching("standards", found)], ["ul_standard", "ansi_standard"])
        self.assertEqual([x.topic for x in _matching("main_bus_material", found)], [])
        self.assertEqual([x.topic for x in _matching("bus", found)], ["main_bus_ampacity"])

    def test_groq_request_too_large_says_what_to_do(self) -> None:
        import io
        import urllib.error

        from agents.spec_compliance import llm_client

        error = urllib.error.HTTPError("https://api.groq.com", 413, "Request Entity Too Large", {},
                                       io.BytesIO(b'{"error":{"message":"Request too large ... Limit 8000"}}'))
        with patch.dict("os.environ", {"GROQ_API_KEY": "test"}), \
                patch.object(llm_client.urllib.request, "urlopen", side_effect=error) as call:
            with self.assertRaisesRegex(RuntimeError, "KAYA_PROVIDER=gemini"):
                llm_client._ask_groq("system", "prompt", Finding, 1000)
        self.assertEqual(call.call_count, 1)  # no pointless retries

    def test_model_without_a_price_reports_zero_and_warns(self) -> None:
        import contextlib
        import io

        from agents.spec_compliance import llm_client

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(llm_client._cost(llm_client.GEMINI_PRICES, "gemini-unlisted", 1000, 1000), 0.0)
        self.assertIn("not its real cost", err.getvalue())
        self.assertAlmostEqual(llm_client._cost(llm_client.GEMINI_PRICES, "gemini-4-hydrogen", 10**6, 10**6), 9.0)


if __name__ == "__main__":
    unittest.main()
