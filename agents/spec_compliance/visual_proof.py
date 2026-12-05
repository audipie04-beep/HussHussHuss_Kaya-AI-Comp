"""Visual proof renderer for Spec Compliance Checker.

Opens the actual PDF page for each verified finding, highlights the exact cited quote
in color (green = complies, red = deviates, amber = missing/unclear), saves PNG snapshots,
and writes a self-contained HTML viewer (`report.html`) for demos and human review.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import pymupdf
from pydantic import BaseModel

from shared.documents import Document
from shared.schemas import Finding


class VisualProofRef(BaseModel):
    """Reference to a rendered PDF page with the verified quote highlighted."""

    finding_id: str
    doc_id: str
    page: int
    image_path: str

STATUS_COLORS: dict[str, tuple[float, float, float]] = {
    "complies": (0.72, 0.95, 0.72),
    "deviates": (1.0, 0.72, 0.72),
    "missing": (1.0, 0.90, 0.55),
    "unclear": (1.0, 0.90, 0.55),
}

BADGE_STYLES: dict[str, str] = {
    "complies": "background:#dcfce7;color:#166534;",
    "deviates": "background:#fee2e2;color:#991b1b;",
    "missing": "background:#fef3c7;color:#92400e;",
    "unclear": "background:#fef3c7;color:#92400e;",
    "passes": "background:#16a34a;color:#ffffff;",
    "fails": "background:#dc2626;color:#ffffff;",
    "needs_review": "background:#d97706;color:#ffffff;",
}


def _find_quote_rects(page: pymupdf.Page, quote: str) -> list[pymupdf.Rect]:
    """Find bounding rectangles for a quote on a PDF page, handling line wraps."""
    cleaned = re.sub(r"\s+", " ", quote).strip()
    if not cleaned:
        return []

    rects = page.search_for(cleaned)
    if rects:
        return rects

    # Fallback: try progressively shorter word windows if a PDF line break split the quote.
    words = cleaned.split()
    for window in (min(6, len(words)), min(4, len(words)), min(3, len(words))):
        if window < 2:
            break
        for start in range(0, len(words) - window + 1):
            chunk = " ".join(words[start : start + window])
            chunk_rects = page.search_for(chunk)
            if chunk_rects:
                return chunk_rects
    return []


def render_visual_proofs(
    findings: list[Finding],
    docs: list[Document],
    output_dir: str | Path,
    item_id: str = "",
    vendor_id: str | None = None,
    verdict: str = "needs_review",
    dpi: int = 150,
    contradictions: list | None = None,
) -> list[VisualProofRef]:
    """Highlight verified quotes on PDF pages and generate PNGs + report.html."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    docs_by_id = {d.doc_id: d for d in docs}

    refs: list[VisualProofRef] = []
    images_by_finding: dict[str, list[tuple[str, int, str, str]]] = {}

    def _render_ev(tag_id: str, idx: int, ev, color: tuple[float, float, float]) -> str | None:
        if not ev.verified or ev.page is None:
            return None
        doc = docs_by_id.get(ev.doc_id)
        if doc is None or doc.path.suffix.lower() != ".pdf" or not doc.path.exists():
            return None
        with pymupdf.open(doc.path) as pdf:
            page_index = ev.page - 1
            if page_index < 0 or page_index >= len(pdf):
                return None
            page = pdf[page_index]
            for rect in _find_quote_rects(page, ev.quote):
                annot = page.add_highlight_annot(rect)
                annot.set_colors(stroke=color)
                annot.update()
            safe_doc = re.sub(r"[^A-Za-z0-9_-]+", "_", ev.doc_id)
            filename = f"{tag_id}_{idx}_{safe_doc}_p{ev.page}.png"
            img_path = out_path / filename
            page.get_pixmap(dpi=dpi).save(str(img_path))
        refs.append(
            VisualProofRef(
                finding_id=tag_id,
                doc_id=ev.doc_id,
                page=ev.page,
                image_path=str(img_path),
            )
        )
        return filename

    for finding in findings:
        color = STATUS_COLORS.get(finding.status, (1.0, 0.92, 0.45))
        for idx, ev in enumerate(finding.evidence, start=1):
            filename = _render_ev(finding.finding_id, idx, ev, color)
            if filename:
                images_by_finding.setdefault(finding.finding_id, []).append(
                    (ev.doc_id, ev.page, ev.quote, filename)
                )

    contradiction_images: dict[str, list[tuple[str, int, str, str]]] = {}
    for c in contradictions or []:
        if not getattr(c, "verified", False):
            continue
        for idx, ev in enumerate((c.evidence_a, c.evidence_b), start=1):
            filename = _render_ev(c.contradiction_id, idx, ev, (1.0, 0.65, 0.65))
            if filename:
                contradiction_images.setdefault(c.contradiction_id, []).append(
                    (ev.doc_id, ev.page, ev.quote, filename)
                )

    _write_html_report(
        out_path / "report.html",
        findings=findings,
        images_by_finding=images_by_finding,
        item_id=item_id,
        vendor_id=vendor_id,
        verdict=verdict,
        contradictions=contradictions or [],
        contradiction_images=contradiction_images,
    )
    return refs


def _write_html_report(
    report_path: Path,
    findings: list[Finding],
    images_by_finding: dict[str, list[tuple[str, int, str, str]]],
    item_id: str,
    vendor_id: str | None,
    verdict: str,
    contradictions: list | None = None,
    contradiction_images: dict[str, list[tuple[str, int, str, str]]] | None = None,
) -> None:
    verdict_style = BADGE_STYLES.get(verdict, "background:#334155;color:#fff;")
    contradiction_cards: list[str] = []
    for c in contradictions or []:
        if not getattr(c, "verified", False):
            continue
        c_imgs = ""
        for doc_id, page_num, quote, filename in (contradiction_images or {}).get(c.contradiction_id, []):
            c_imgs += (
                f'<div style="flex:1;min-width:260px;border:1px solid #fecaca;border-radius:8px;padding:10px;background:#fff;">'
                f'<div style="font-size:12px;color:#991b1b;margin-bottom:6px;">'
                f'<strong>{html.escape(doc_id)}</strong> — Page {page_num}</div>'
                f'<div style="font-size:12px;background:#fef2f2;padding:6px;border-left:3px solid #dc2626;margin-bottom:8px;">'
                f'"{html.escape(quote)}"</div>'
                f'<img src="{html.escape(filename)}" style="width:100%;border:1px solid #fecaca;border-radius:4px;" />'
                f"</div>"
            )
        contradiction_cards.append(
            f'<div style="border:2px solid #dc2626;border-radius:10px;padding:16px;margin-bottom:18px;background:#fef2f2;">'
            f'<div style="font-weight:700;color:#991b1b;font-size:15px;">'
            f'SUPPLIER CONTRADICTION ({html.escape(c.contradiction_id)}) · {html.escape(c.topic)}</div>'
            f'<div style="margin-top:6px;font-size:14px;color:#7f1d1d;">'
            f'<strong>Claim A:</strong> {html.escape(c.claim_a)} &nbsp;vs&nbsp; '
            f'<strong>Claim B:</strong> {html.escape(c.claim_b)}</div>'
            f'<div style="margin-top:6px;font-size:13px;color:#334155;">{html.escape(c.explanation)}</div>'
            f'<div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:12px;">{c_imgs}</div>'
            f"</div>"
        )
    cards: list[str] = []

    for f in findings:
        badge_style = BADGE_STYLES.get(f.status, "")
        human_tag = (
            '<span style="background:#fef08a;color:#854d0e;padding:2px 8px;'
            'border-radius:999px;font-size:12px;margin-left:8px;">Needs Human Review</span>'
            if f.needs_human
            else ""
        )
        imgs_html = ""
        for doc_id, page_num, quote, filename in images_by_finding.get(f.finding_id, []):
            imgs_html += (
                f'<div style="flex:1;min-width:280px;border:1px solid #e2e8f0;border-radius:8px;padding:10px;">'
                f'<div style="font-size:12px;color:#475569;margin-bottom:6px;">'
                f'<strong>{html.escape(doc_id)}</strong> — Page {page_num}</div>'
                f'<div style="font-size:12px;background:#f8fafc;padding:6px;border-left:3px solid #64748b;margin-bottom:8px;">'
                f'"{html.escape(quote)}"</div>'
                f'<img src="{html.escape(filename)}" style="width:100%;border:1px solid #cbd5e1;border-radius:4px;" />'
                f"</div>"
            )
        proof_block = (
            f'<div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:12px;">{imgs_html}</div>'
            if imgs_html
            else ""
        )
        cards.append(
            f'<div style="border:1px solid #e2e8f0;border-radius:10px;padding:16px;margin-bottom:16px;background:#fff;">'
            f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">'
            f'<div><strong>{html.escape(f.finding_id)}</strong> · {html.escape(f.topic)}'
            f'<span style="{badge_style}padding:2px 10px;border-radius:999px;font-size:12px;margin-left:10px;">'
            f'{html.escape(f.status.upper())}</span>{human_tag}</div>'
            f'<div style="font-size:12px;color:#64748b;">Confidence: {f.confidence:.2f}</div>'
            f"</div>"
            f'<div style="margin-top:8px;font-size:14px;">'
            f'<strong>Expected:</strong> {html.escape(str(f.expected))} &nbsp;|&nbsp; '
            f'<strong>Found:</strong> {html.escape(str(f.found))}</div>'
            f'<div style="margin-top:6px;font-size:14px;color:#334155;">{html.escape(f.explanation)}</div>'
            f"{proof_block}"
            f"</div>"
        )

    doc_html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>Spec Compliance Proof — {html.escape(item_id)}</title>"
        "</head><body style='font-family:system-ui,sans-serif;background:#f1f5f9;margin:0;padding:24px;color:#0f172a;'>"
        "<div style='max-width:1100px;margin:0 auto;'>"
        "<div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:20px;'>"
        f"<div><h1 style='margin:0;font-size:22px;'>Spec Compliance Visual Proof</h1>"
        f"<div style='color:#475569;font-size:14px;margin-top:4px;'>Item: <strong>{html.escape(item_id)}</strong>"
        f" · Vendor: <strong>{html.escape(str(vendor_id or 'N/A'))}</strong></div></div>"
        f"<div style='{verdict_style}padding:8px 16px;border-radius:999px;font-weight:700;font-size:14px;'>"
        f"VERDICT: {html.escape(verdict.upper())}</div></div>"
        f"{''.join(contradiction_cards)}"
        f"{''.join(cards)}"
        "</div></body></html>"
    )
    report_path.write_text(doc_html, encoding="utf-8")
