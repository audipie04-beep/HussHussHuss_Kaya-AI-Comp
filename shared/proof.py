"""Proof checker: confirms every quoted piece of evidence really exists in its document.

Findings whose evidence can't be found, or whose confidence is low, are sent to a person.
"""

import os
import re
from difflib import SequenceMatcher

from shared.documents import Document
from shared.schemas import Finding

THRESHOLD = float(os.getenv("KAYA_CONFIDENCE_THRESHOLD", "0.7"))


def _normalize(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                                         "–": "-", "—": "-", " ": " "}))
    return re.sub(r"\s+", " ", text).strip()


def quote_found(quote: str, text: str) -> bool:
    """True if the quote appears in the text, ignoring case, spacing and small differences."""
    q, t = _normalize(quote), _normalize(text)
    if not q:
        return False
    if q in t:
        return True
    match = SequenceMatcher(None, q, t, autojunk=False).find_longest_match(0, len(q), 0, len(t))
    return match.size >= 0.9 * len(q)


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
