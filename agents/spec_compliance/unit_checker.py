"""Deterministic engineering unit & math cross-checker for Spec Compliance Checker.

Strict safeguards (by design):
1. Flag-only, NEVER approve: if the math disagrees with the AI's status, it sets
   `needs_human = True` and lowers confidence so a person decides. It NEVER flips
   a finding to `complies` or a verdict to `passes`.
2. Never guess: if a quote has no clean unit, an unknown unit, or multiple ambiguous
   numbers in the same dimension, returns `unclear` and does not guess.
3. Exact verified quotes ONLY: parses numbers strictly from `Evidence.quote` where
   `ev.verified == True` (never from LLM-summarized `expected` / `found` fields).
4. Pure numeric units only (V/kV, A/kA/kAIC, years/months, Hz, phases, wires). Material/text
   comparisons like copper vs aluminum are intentionally left to text matching.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from shared.schemas import Finding

Dimension = Literal["voltage", "current", "duration", "frequency", "phases", "wires"]
CheckVerdict = Literal["math_complies", "math_deviates", "unclear"]


@dataclass(frozen=True)
class Quantity:
    dimension: Dimension
    value: float  # Normalized to base unit: V, A, months, Hz
    base_unit: str
    raw: str


# Clean, unambiguous unit patterns only.
_PATTERNS: list[tuple[Dimension, str, float, re.Pattern[str]]] = [
    # 3-phase notation "480Y/277V", "480/277V" or "277/480 VAC" -> the larger number (line-to-line).
    # Without the Y, "480/277V" used to be read as 277 V and flagged a compliant vendor.
    ("voltage", "V", 1.0, re.compile(r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*Y?\s*/\s*(\d+(?:\.\d+)?)\s*V(?:AC)?\b", re.IGNORECASE)),
    ("voltage", "V", 1000.0, re.compile(r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*kV(?:AC)?\b", re.IGNORECASE)),
    ("voltage", "V", 1.0, re.compile(r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*V(?:AC)?\b", re.IGNORECASE)),
    # Current / interrupting capacity: kA / kAIC / A / AIC
    ("current", "A", 1000.0, re.compile(r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*kA(?:IC)?\b", re.IGNORECASE)),
    ("current", "A", 1.0, re.compile(r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*A(?:IC|mps?)?\b", re.IGNORECASE)),
    # Duration / warranty: years / months (supports "5-year", "5 years", "60 months", "36-month")
    ("duration", "months", 12.0, re.compile(r"\b(\d+(?:\.\d+)?)\s*[-\s]?(?:years?|yrs?)\b", re.IGNORECASE)),
    ("duration", "months", 1.0, re.compile(r"\b(\d+(?:\.\d+)?)\s*[-\s]?(?:months?|mos?)\b", re.IGNORECASE)),
    # Frequency: Hz
    ("frequency", "Hz", 1.0, re.compile(r"\b(\d+(?:\.\d+)?)\s*Hz\b", re.IGNORECASE)),
    # System configuration: "3-phase", "3 PH", "4-wire"
    ("phases", "phases", 1.0, re.compile(r"\b(\d)\s*[-\s]?(?:phase|ph)\b", re.IGNORECASE)),
    ("wires", "wires", 1.0, re.compile(r"\b(\d)\s*[-\s]?wires?\b", re.IGNORECASE)),
]

# Dimensions where the supplier value must be >= spec value ("minimum" ratings).
_MIN_DIMENSIONS: set[Dimension] = {"current", "duration"}
# Dimensions where the supplier value must match the spec value (within 1% tolerance).
_EXACT_DIMENSIONS: set[Dimension] = {"voltage", "frequency", "phases", "wires"}
# An equipment voltage rating written as a ceiling ("635VAC Maximum", "600 V class", "up to 600V") is met
# by any system voltage at or below it; so is a spec voltage written as a floor ("600V class or higher").
_SUPPLIER_VOLTAGE_CEILING = re.compile(r"\b(?:max(?:imum)?|class|up to|or less|and below)\b", re.IGNORECASE)
_SPEC_VOLTAGE_FLOOR = re.compile(r"\b(?:or (?:higher|greater|more|above)|minimum|at least|class)\b", re.IGNORECASE)


def _extract_quantities(quote: str) -> dict[Dimension, list[Quantity]]:
    """Extract all cleanly-unitized quantities from a single verified quote."""
    found: dict[Dimension, list[Quantity]] = {}
    masked = quote

    for dim, base_unit, mult, pattern in _PATTERNS:
        for match in pattern.finditer(masked):
            numbers = [g.replace(",", "") for g in match.groups() if g]
            try:
                val = max(float(n) for n in numbers) * mult
            except ValueError:
                continue
            qty = Quantity(dimension=dim, value=val, base_unit=base_unit, raw=match.group(0))
            found.setdefault(dim, []).append(qty)
        # Mask matched spans so "480Y/277V" or "0.48 kV" isn't double-matched by a simpler pattern.
        masked = pattern.sub(lambda m: " " * len(m.group(0)), masked)

    return found


def _pick_single_quantity(quotes: list[str], dimension: Dimension) -> Quantity | None:
    """Return the unique quantity for `dimension` across quotes, or None if ambiguous."""
    quantities: list[Quantity] = []
    for q in quotes:
        quantities.extend(_extract_quantities(q).get(dimension, []))

    if not quantities:
        return None

    # Allow duplicate mentions of the exact same normalized value (e.g. "65,000 A (65 kA)").
    first = quantities[0]
    for other in quantities[1:]:
        tol = max(1e-6, 0.005 * abs(first.value))
        if abs(other.value - first.value) > tol:
            # Multiple distinct numbers in the same dimension -> ambiguous, never guess!
            return None
    return first


def _infer_dimension(topic: str, spec_quotes: list[str], supplier_quotes: list[str]) -> Dimension | None:
    """Infer the target physical dimension cleanly from topic + verified quotes."""
    low = topic.lower()
    if any(k in low for k in ("volt", "kv")):
        return "voltage"
    if any(k in low for k in ("freq", "hz")):
        return "frequency"
    if any(k in low for k in ("warrant", "valid", "duration", "year", "month")):
        return "duration"
    # "fault" only for fault current, not ground-fault protection (a pickup setting, not a rating).
    if any(k in low for k in ("amp", "bus_rat", "current", "short_circuit", "aic", "sccr", "interrupt")) or (
            "fault" in low and "ground" not in low):
        return "current"

    # Fallback: only if BOTH spec and supplier quotes share exactly one common dimension.
    spec_dims = {d for q in spec_quotes for d in _extract_quantities(q)}
    supp_dims = {d for q in supplier_quotes for d in _extract_quantities(q)}
    common = spec_dims & supp_dims
    if len(common) == 1:
        return next(iter(common))
    # Several values that must all match exactly (e.g. "480Y/277V, 3-phase, 4-wire, 60 Hz"): all get compared.
    if common and common <= _EXACT_DIMENSIONS:
        return sorted(common)[0]
    return None


def compare_verified_quotes(
    topic: str,
    spec_quotes: list[str],
    supplier_quotes: list[str],
) -> tuple[CheckVerdict, str]:
    """Deterministically compare verified spec and supplier quotes.

    Returns (verdict, detail_note). Never guesses on ambiguous/unparsed units.
    """
    # Everything here is a minimum or an exact match. A maximum ("lead time shall not exceed 6 months",
    # "maximum 1200A") would be checked backwards, so leave it to the model and a person.
    spec_low = " ".join(spec_quotes).lower()
    if re.search(r"\b(?:max(?:imum)?|not (?:to )?exceed|no more than|or less|at most)\b", spec_low) or any(
            k in topic.lower() for k in ("lead", "delivery", "schedule")):
        return "unclear", ""

    dim = _infer_dimension(topic, spec_quotes, supplier_quotes)
    if dim is None:
        return "unclear", ""

    spec_q = _pick_single_quantity(spec_quotes, dim)
    supp_q = _pick_single_quantity(supplier_quotes, dim)
    if spec_q is None or supp_q is None:
        return "unclear", ""

    tol = max(1e-6, 0.01 * abs(spec_q.value))
    if dim in _EXACT_DIMENSIONS:
        # A system rating matches only if every exact value both quotes state matches: "480Y/277V, 60 Hz"
        # against "480Y/277V, 50 Hz" is a deviation even though the voltage agrees. Only for exact
        # dimensions: an interrupting rating "at 600V" against "at 480V" is not a deviation.
        for other in sorted(_EXACT_DIMENSIONS - {dim}):
            a, b = _pick_single_quantity(spec_quotes, other), _pick_single_quantity(supplier_quotes, other)
            if a and b and abs(a.value - b.value) > max(1e-6, 0.01 * abs(a.value)):
                return "math_deviates", f"{b.raw} ({b.value:g} {other}) != {a.raw} ({a.value:g} {other})"
        if dim == "voltage" and (_SUPPLIER_VOLTAGE_CEILING.search(" ".join(supplier_quotes))
                                 or _SPEC_VOLTAGE_FLOOR.search(spec_low)):
            if supp_q.value + tol >= spec_q.value:
                return "math_complies", (f"{supp_q.raw} ({supp_q.value:g} V rating) >= {spec_q.raw} "
                                         f"({spec_q.value:g} V)")
            return "math_deviates", f"{supp_q.raw} ({supp_q.value:g} V rating) < {spec_q.raw} ({spec_q.value:g} V)"
        if abs(supp_q.value - spec_q.value) <= tol:
            return "math_complies", f"{supp_q.raw} ({supp_q.value:g} {dim}) == {spec_q.raw} ({spec_q.value:g} {dim})"
        return "math_deviates", f"{supp_q.raw} ({supp_q.value:g} {dim}) != {spec_q.raw} ({spec_q.value:g} {dim})"

    if dim in _MIN_DIMENSIONS:
        if supp_q.value + tol >= spec_q.value:
            return "math_complies", f"{supp_q.raw} ({supp_q.value:g} {supp_q.base_unit}) >= {spec_q.raw} ({spec_q.value:g} {spec_q.base_unit})"
        return "math_deviates", f"{supp_q.raw} ({supp_q.value:g} {supp_q.base_unit}) < {spec_q.raw} ({spec_q.value:g} {spec_q.base_unit})"

    return "unclear", ""


def check_finding_units(
    finding: Finding,
    spec_doc_id: str,
    product_doc_ids: set[str],
) -> bool:
    """Run flag-only numeric unit cross-check on one finding using verified quotes ONLY.

    Returns True if a disagreement was flagged for human review.
    NEVER flips a finding to `complies` or reduces `needs_human`.
    """
    if finding.status not in ("complies", "deviates"):
        return False

    spec_quotes = [ev.quote for ev in finding.evidence if ev.verified and ev.doc_id == spec_doc_id]
    supplier_quotes = [ev.quote for ev in finding.evidence if ev.verified and ev.doc_id in product_doc_ids]
    if not spec_quotes or not supplier_quotes:
        return False

    math_verdict, detail = compare_verified_quotes(finding.topic, spec_quotes, supplier_quotes)
    if math_verdict == "unclear":
        return False

    disagrees = (
        (finding.status == "complies" and math_verdict == "math_deviates")
        or (finding.status == "deviates" and math_verdict == "math_complies")
    )
    if not disagrees:
        return False

    # Safeguard 1: ONLY flag for human review; NEVER flip status to complies/passes.
    finding.needs_human = True
    finding.confidence = min(finding.confidence, 0.5)
    note = f" [Unit check flag: AI marked '{finding.status}' but verified quotes compute {detail}]"
    if note not in finding.explanation:
        finding.explanation = finding.explanation.rstrip() + note
    return True
