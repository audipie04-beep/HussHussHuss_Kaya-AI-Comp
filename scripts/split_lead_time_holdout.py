"""Split the researched lead-time figures into a build table and a held-out table.

Fixed before any figure was looked at, so the split can't be tuned to the results:
  1. Rows whose quote isn't found word for word on the page (check_lead_time_sources.check) are dropped.
  2. Duplicate rows (same page and quote) are kept once.
  3. Rows are grouped by the original data source: the `cites` column if the page repeats another
     source's numbers, otherwise the publisher. A source's figures for one category stay together,
     so the same underlying number can't be in both tables.
  4. For each category with at least 3 source groups, 30% of the groups (at least 1, always leaving
     2 to build from) go to the held-out table, picked by a fixed hash of the category and group.
     Categories with fewer than 3 groups are all used for building.

Usage: python scripts/split_lead_time_holdout.py OUT_DIR FILE.csv [FILE.csv ...]
Prints counts only, never figures.
"""

from __future__ import annotations

import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

from check_lead_time_sources import check, normalise

SALT = "lead-time-holdout-v1"
HOLD_SHARE = 0.3


def group_of(row: dict) -> str:
    return normalise(row.get("cites") or "") or normalise(row["publisher"])


def main(out_dir: str, files: list[str]) -> None:
    rows, fields, seen = [], None, set()
    dropped: dict[str, int] = defaultdict(int)
    for name in files:
        with open(name, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            fields = fields or reader.fieldnames
            for row in reader:
                key = (row["url"].strip().rstrip("/"), normalise(row["quote"]))
                if key in seen:
                    continue
                seen.add(key)
                status, _ = check(row["url"], row["quote"])
                if status != "FOUND":
                    dropped[row["category"]] += 1
                    continue
                rows.append(row)

    by_cat: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_cat[row["category"]][group_of(row)].append(row)

    build, hold = [], []
    print(f"{'category':28} build groups/rows   held-out groups/rows   dropped (quote not found)")
    for cat in sorted(by_cat):
        groups = sorted(by_cat[cat], key=lambda g: hashlib.sha256(f"{SALT}|{cat}|{g}".encode()).hexdigest())
        n_hold = 0
        if len(groups) >= 3:
            n_hold = min(max(1, round(HOLD_SHARE * len(groups))), len(groups) - 2)
        held = set(groups[:n_hold])
        b = [r for g in groups if g not in held for r in by_cat[cat][g]]
        h = [r for g in groups if g in held for r in by_cat[cat][g]]
        build += b
        hold += h
        print(f"{cat:28} {len(groups) - n_hold:>5} / {len(b):<12} {n_hold:>5} / {len(h):<14} {dropped.get(cat, 0)}")
    for cat in sorted(set(dropped) - set(by_cat)):
        print(f"{cat:28} {0:>5} / {0:<12} {0:>5} / {0:<14} {dropped[cat]}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("build.csv", build), ("holdout.csv", hold)):
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(sorted(part, key=lambda r: (r["category"], r["row_id"])))
    print(f"wrote {len(build)} build rows and {len(hold)} held-out rows to {out}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1], sys.argv[2:])
