"""Table-aware PDF extraction helper for Spec Compliance Checker.

Uses PyMuPDF's built-in table detector (`page.find_tables()`) to convert multi-column
engineering rating tables (voltage, bus ampacity, short-circuit kA, breaker frames)
into clean Markdown tables so the LLM never confuses row/column alignment.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf


def _clean_cell(value: str | None) -> str:
    if value is None:
        return ""
    # Replace internal newlines with " / " so multi-line voltage/rating stacks stay readable.
    parts = [re.sub(r"\s+", " ", line).strip() for line in value.splitlines()]
    parts = [p for p in parts if p]
    return " / ".join(parts).replace("|", "\\|")


def _table_to_markdown(rows: list[list[str | None]], max_rows: int = 30) -> str:
    cleaned_rows: list[list[str]] = []
    for row in rows[:max_rows]:
        cleaned = [_clean_cell(cell) for cell in row]
        if any(cleaned):
            cleaned_rows.append(cleaned)

    if len(cleaned_rows) < 2:
        return ""

    # Drop columns that are completely empty across all rows.
    num_cols = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (num_cols - len(r)) for r in cleaned_rows]
    non_empty_cols = [c for c in range(num_cols) if any(r[c] for r in padded)]
    if len(non_empty_cols) < 2:
        return ""

    compact = [[r[c] for c in non_empty_cols] for r in padded]
    header = compact[0]
    sep = ["---"] * len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in compact[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def extract_page_tables(pdf_path: str | Path, page_numbers: list[int]) -> dict[int, list[str]]:
    """Extract Markdown tables for the requested 1-based page numbers of a PDF."""
    path = Path(pdf_path)
    if path.suffix.lower() != ".pdf" or not path.exists() or not page_numbers:
        return {}

    result: dict[int, list[str]] = {}
    with pymupdf.open(path) as pdf:
        total = len(pdf)
        for page_num in page_numbers:
            if page_num < 1 or page_num > total:
                continue
            page = pdf[page_num - 1]
            try:
                finder = page.find_tables()
            except Exception:
                continue
            md_tables: list[str] = []
            for table in finder.tables:
                md = _table_to_markdown(table.extract())
                if md:
                    md_tables.append(md)
            if md_tables:
                result[page_num] = md_tables
    return result
