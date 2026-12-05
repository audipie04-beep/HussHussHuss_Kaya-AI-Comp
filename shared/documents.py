"""Load PDF, text and CSV files as numbered pages so every answer can cite a page."""

from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass
class Document:
    doc_id: str
    path: Path
    pages: list[str]  # pages[0] is page 1. For CSV files each line is one "page".

    def to_prompt(self) -> str:
        """Format the document for a prompt, with page numbers the model can cite."""
        unit = "line" if self.path.suffix.lower() == ".csv" else "page"
        parts = [f'<document doc_id="{self.doc_id}" file="{self.path.name}">']
        for number, text in enumerate(self.pages, start=1):
            parts.append(f'<{unit} number="{number}">\n{text.strip()}\n</{unit}>')
        parts.append("</document>")
        return "\n".join(parts)


def _pdf_page_text(page: pymupdf.Page, flags: int) -> str:
    """A page's text, with each table written row by row ("| Offloading |  | X |") so a mark in a
    table keeps its column. Plain text extraction loses which column an X was in."""
    tables = page.find_tables().tables
    if not tables:
        return page.get_text(flags=flags)
    boxes = [pymupdf.Rect(table.bbox) for table in tables]
    parts = []
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks", flags=flags):
        middle = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
        if not any(middle in box for box in boxes):  # the tables' own text is written below
            parts.append((y0, x0, text.strip()))
    for table, box in zip(tables, boxes):
        rows = ("| " + " | ".join(" ".join((cell or "").split()) for cell in row) + " |" for row in table.extract())
        parts.append((box.y0, box.x0, "\n".join(rows)))
    return "\n".join(text for _, _, text in sorted(parts))


def load(path: str | Path, doc_id: str | None = None) -> Document:
    """Load a .pdf, .csv, .txt or .md file. doc_id defaults to the file name without extension."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        # Expand ligatures (one "ﬁ" character becomes "fi") so quotes copied by the model still match.
        flags = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES
        with pymupdf.open(path) as pdf:
            pages = [_pdf_page_text(page, flags) for page in pdf]
    elif suffix == ".csv":
        pages = path.read_text(encoding="utf-8").splitlines()
    else:
        # Text files: separate pages with a form feed character (\f) if you need more than one.
        pages = path.read_text(encoding="utf-8").split("\f")
    return Document(doc_id or path.stem, path, pages)
