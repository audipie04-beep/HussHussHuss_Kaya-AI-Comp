"""Make highlighted copies of the documents an agent cites, so a person can see each quote in place.

Works with any agent's output.
Run:
    python -m agents.bid_leveler.agent input.json > output.json
    python -m shared.highlight output.json input.json [out_folder]

Writes one PDF per cited document into out_folder (default: highlights/). Every verified quote is
highlighted (green = complies, red = deviates, yellow = missing or unclear) with its finding attached
as a note. Text and CSV files are turned into PDFs first.
"""

import json
import sys
from pathlib import Path

import pymupdf

from shared.documents import load

COLORS = {"complies": (0.55, 0.9, 0.55), "deviates": (1, 0.55, 0.55)}
YELLOW = (1, 0.88, 0.35)
SEARCH = pymupdf.TEXTFLAGS_SEARCH & ~pymupdf.TEXT_PRESERVE_LIGATURES  # match "fi" against a "ﬁ" ligature


def _paths(value) -> list[Path]:
    """Every existing file path mentioned anywhere in the agent's input."""
    if isinstance(value, dict):
        return [p for v in value.values() for p in _paths(v)]
    if isinstance(value, list):
        return [p for v in value for p in _paths(v)]
    if isinstance(value, str) and Path(value).is_file():
        return [Path(value)]
    return []


def _as_pdf(path: Path) -> pymupdf.Document:
    if path.suffix.lower() == ".pdf":
        return pymupdf.open(path)
    pages = load(path).pages
    if path.suffix.lower() == ".csv":  # CSV evidence cites line numbers: put every line on one page
        pages = ["\n".join(pages)]
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page(width=612, height=792)
        page.insert_textbox(pymupdf.Rect(40, 40, 572, 752), text.strip(), fontsize=9, fontname="cour")
    return pdf


def highlight(output: dict, agent_input: dict, out: Path) -> list[Path]:
    files = {p.name: p for p in _paths(agent_input)}
    cited: dict[str, list[tuple[dict, dict]]] = {}
    for finding in output["findings"]:
        for ev in finding["evidence"]:
            if ev["verified"] and ev["file"] in files:
                cited.setdefault(ev["file"], []).append((finding, ev))

    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, items in cited.items():
        path = files[name]
        pdf = _as_pdf(path)
        for finding, ev in items:
            page = pdf[0 if path.suffix.lower() == ".csv" else (ev["page"] or 1) - 1]
            quote = " ".join(ev["quote"].split())
            # A quote from a table row ("Spare parts |  | X") isn't one run of text in the PDF:
            # fall back to its longest cell, then to its first 40 characters.
            cells = sorted((c.strip() for c in quote.split("|") if len(c.strip()) > 3), key=len, reverse=True)
            hits = next((h for q in (quote, *cells[:1], quote[:40]) if (h := page.search_for(q, quads=True, flags=SEARCH))), [])
            if not hits:
                continue
            annot = page.add_highlight_annot(hits)
            annot.set_colors(stroke=COLORS.get(finding["status"], YELLOW))
            annot.set_info(title=finding["topic"], content=f"{finding['status']}: {finding['explanation']}")
            annot.update()
        target = out / f"{path.stem}.highlighted.pdf"
        pdf.save(target)
        written.append(target)
    return written


if __name__ == "__main__":
    output = json.loads(Path(sys.argv[1]).read_text())
    agent_input = json.loads(Path(sys.argv[2]).read_text())
    for path in highlight(output, agent_input, Path(sys.argv[3] if len(sys.argv) > 3 else "highlights")):
        print("wrote", path)
