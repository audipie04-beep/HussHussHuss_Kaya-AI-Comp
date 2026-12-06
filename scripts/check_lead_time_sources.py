"""Check that a quote appears word for word on a web page (HTML or PDF), using the raw page.

Search-result snippets and page summaries can paraphrase. This fetches the page itself with curl,
turns it into plain text and looks for the quote after normalising case, whitespace, quote marks and
dashes. Nothing else is loosened, so numbers and words must match exactly.

Usage:
  python scripts/check_lead_time_sources.py URL "quote"          prints FOUND, NOT_FOUND or FETCH_FAILED (+ reason)
  python scripts/check_lead_time_sources.py --csv FILE.csv       checks every row's url + quote columns
  python scripts/check_lead_time_sources.py --text URL           prints the page's plain text (to find the exact words)

Pages are cached in ~/.cache/kaya_lead_time_pages (or $LEAD_TIME_PAGE_CACHE) so repeated checks don't refetch.
"""

from __future__ import annotations

import csv
import hashlib
import html
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
CACHE = Path(os.environ.get("LEAD_TIME_PAGE_CACHE") or Path.home() / ".cache" / "kaya_lead_time_pages")

_TRANSLATE = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "″": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
    " ": " ", " ": " ", " ": " ", "​": "", "­": "",
})


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE).lower()
    return re.sub(r"\s+", " ", text).strip()


def fetch(url: str, timeout: int = 40) -> tuple[bytes, str]:
    """Return (body, problem). problem is "" when the page was fetched."""
    CACHE.mkdir(parents=True, exist_ok=True)
    key = CACHE / hashlib.sha256(url.encode()).hexdigest()
    if key.exists():
        return key.read_bytes(), ""
    proc = subprocess.run(["curl", "-sL", "--compressed", "-m", str(timeout), "-A", UA,
                           "-w", "\n__HTTP__%{http_code}", url], capture_output=True)
    body, _, code = proc.stdout.rpartition(b"\n__HTTP__")
    code = code.decode(errors="replace").strip()
    if proc.returncode != 0 or not code.startswith("2"):
        return b"", f"http {code or '?'} (curl exit {proc.returncode})"
    key.write_bytes(body)
    return body, ""


def page_text(body: bytes) -> str:
    if body[:5] == b"%PDF-":
        import fitz  # pymupdf
        with fitz.open(stream=body, filetype="pdf") as doc:
            return "\n".join(page.get_text() for page in doc)
    text = body.decode("utf-8", errors="replace")
    text = re.sub(r"(?is)<(script|style|noscript|svg)\b.*?</\1>", " ", text)
    text = re.sub(r"(?s)<!--.*?-->", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return html.unescape(text)


def check(url: str, quote: str) -> tuple[str, str]:
    body, problem = fetch(url)
    if problem:
        return "FETCH_FAILED", problem
    text = normalise(page_text(body))
    if not text:
        return "FETCH_FAILED", "empty page"
    # PDFs break lines mid-sentence and hyphenate across lines; join "trans- formers" as well.
    if normalise(quote) in text or normalise(quote) in re.sub(r"(\w)- (\w)", r"\1\2", text):
        return "FOUND", ""
    return "NOT_FOUND", f"page has {len(text)} characters of text"


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[1] == "--csv":
        bad = 0
        with open(argv[2], newline="", encoding="utf-8") as fh:
            for line, row in enumerate(csv.DictReader(fh), start=2):
                status, why = check(row["url"], row["quote"])
                bad += status != "FOUND"
                print(f"line {line}\t{row.get('row_id', '')}\t{status}\t{why}")
        return 1 if bad else 0
    if len(argv) == 3 and argv[1] == "--text":
        body, problem = fetch(argv[2])
        print(problem or page_text(body))
        return 0
    if len(argv) == 3:
        status, why = check(argv[1], argv[2])
        print(status, why)
        return 0 if status == "FOUND" else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
