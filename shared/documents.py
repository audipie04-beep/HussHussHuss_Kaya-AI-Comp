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


def load(path: str | Path, doc_id: str | None = None) -> Document:
    """Load a .pdf, .csv, .txt or .md file. doc_id defaults to the file name without extension."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        # Expand ligatures (one "ﬁ" character becomes "fi") so quotes copied by the model still match.
        flags = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES
        with pymupdf.open(path) as pdf:
            pages = [page.get_text(flags=flags) for page in pdf]
    elif suffix == ".csv":
        pages = path.read_text(encoding="utf-8").splitlines()
    else:
        # Text files: separate pages with a form feed character (\f) if you need more than one.
        pages = path.read_text(encoding="utf-8").split("\f")
    return Document(doc_id or path.stem, path, pages)
