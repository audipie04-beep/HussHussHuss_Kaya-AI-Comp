"""Proof checker: confirms every quoted piece of evidence really exists in its document.

Findings whose evidence can't be found, or whose confidence is low, are sent to a person.
"""

import os
import re
from collections import Counter
from difflib import SequenceMatcher

from shared.documents import Document
from shared.schemas import Finding

THRESHOLD = float(os.getenv("KAYA_CONFIDENCE_THRESHOLD", "0.7"))


def _normalize(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                                         "‐": "-", "‑": "-",  # hyphen, non-breaking hyphen
                                         "–": "-", "—": "-", " ": " "}))
    return re.sub(r"\s+", " ", text).strip()


# Words that flip a statement's meaning. A quote that leaves one out ("Included: offloading" copied
# from "Not included: offloading") reads as the opposite of the document.
_NEGATION = r"(?:not|no|never|none|nor|neither|without|cannot|[a-z]+n't)"


def _negations(text: str) -> int:
    return len(re.findall(rf"\b{_NEGATION}\b", text))


def _cut_meaning(quote: str, lines: str, start: int) -> bool:
    """True if the quote, found at `start`, begins in a way that drops meaning: in the middle of a
    word ("insured" from "uninsured", "compliant" from "non-compliant") or right after a negation
    on the same line ("included" from "not included"). `lines` is the normalized text with its line
    breaks kept, so a "No" ending the line above (a table cell) doesn't count."""
    before = lines[:start].rsplit("\n", 1)[-1]
    if not quote[:1].isalpha():  # "No 1234" is a number, not a negation
        return False
    return bool(re.search(r"[a-z]$|\b(?:non|un|not)-$", before) or re.search(rf"\b{_NEGATION} $", before))


def quote_found(quote: str, text: str) -> bool:
    """True if the quote appears in the text, ignoring case, spacing and small differences, and
    copying it didn't drop or add a negation."""
    q = _normalize(quote)
    # The text's lines, normalized one by one: the same characters as _normalize(text), but line
    # breaks stay "\n" so the checks below know where a line starts.
    lines = "\n".join(line for line in (_normalize(part) for part in text.splitlines()) if line)
    t = lines.replace("\n", " ")
    if not q:
        return False
    start = t.find(q)
    while start >= 0:  # the same words can appear more than once; one clean copy is enough
        # Also not cut from inside a number: "5,000.00 per day" from "$15,000.00 per day".
        cut_number = ((q[:1].isdigit() and re.search(r"\d[.,]?$", t[:start]))
                      or (q[-1:].isdigit() and re.match(r",?\d", t[start + len(q):])))
        if not _cut_meaning(q, lines, start) and not cut_number:
            return True
        start = t.find(q, start + 1)
    if q in t:
        return False
    match = SequenceMatcher(None, q, t, autojunk=False).find_longest_match(0, len(q), 0, len(t))
    if match.size < 0.9 * len(q):
        return False
    # A near match differs from the text only near its start or end (at most 10% of it). Line those
    # parts up with the text, with that much room on each side, and compare the negations.
    slack = len(q) - match.size
    begin = max(0, match.b - match.a)
    low, high = max(0, begin - slack), min(len(t), match.b + len(q) - match.a + slack)
    while low > 0 and t[low - 1].isalnum():  # whole words only, so "note" cut to "no" doesn't count
        low -= 1
    while high < len(t) and t[high].isalnum():
        high += 1
    # A near match may differ in wording, never in a number: "36 months" copied from "12 months"
    # is a different warranty, however long the rest of the quote is.
    if Counter(_numbers(q)) - Counter(_numbers(t[low:high])):
        return False
    return _negations(t[low:high]) == _negations(q) and not _cut_meaning(q, lines, begin)


def _numbers(text: str) -> list[str]:
    """Every number in the text, thousands separators dropped: "$193,500.00" -> "193500.00"."""
    return [n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text)]


def verify(findings: list[Finding], docs: dict[str, Document]) -> list[Finding]:
    """Mark each evidence quote verified or not, and flag findings a person must check."""
    for finding in findings:
        for ev in finding.evidence:
            ev.verified = False
            doc = docs.get(ev.doc_id)
            if doc is None:
                continue
            # Try the cited page first, then every page (the model sometimes cites the wrong page).
            candidates = list(range(1, len(doc.pages) + 1))
            if ev.page in candidates:
                candidates.remove(ev.page)
                candidates.insert(0, ev.page)
            for number in candidates:
                if quote_found(ev.quote, doc.pages[number - 1]):
                    ev.verified, ev.page = True, number
                    break
        if not finding.evidence or not all(ev.verified for ev in finding.evidence):
            finding.confidence = min(finding.confidence, 0.3)
            finding.needs_human = True
        if finding.confidence < THRESHOLD:
            finding.needs_human = True
    return findings
