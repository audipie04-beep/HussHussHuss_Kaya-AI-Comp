"""Score the Lead Time Predictor on published figures it never saw.

data/lead_times/holdout.csv holds figures from sources that were split off before the predictor's
market table was built (scripts/split_lead_time_holdout.py, a fixed rule: by original source, 30% of
sources per category). The predictor reads only market.csv. For each held-out figure, it predicts the
same category from market.csv alone and we check:

  - inside P10-P90:   is the held-out figure's middle inside the predictor's P10-P90?  If the ranges are
                      honest, about 80% should be.
  - overlaps:         does the held-out range overlap P10-P90 at all?
  - width:            how wide P10-P90 is (narrower is more useful, at the same hit rate).

Baseline for comparison: the same percentiles from every source of every category pooled together,
which is what a predictor that ignores the equipment type would say.

Run: python -m agents.lead_time.eval [--as-of YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from datetime import date
from pathlib import Path

from agents.lead_time.agent import _load_market, _percentiles, Input, ItemRequest, run

ROOT = Path(__file__).resolve().parents[2]
MARKET = ROOT / "data" / "lead_times" / "market.csv"
HOLDOUT = ROOT / "data" / "lead_times" / "holdout.csv"


def _num(text: str) -> float | None:
    return float(text) if (text or "").strip() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default="2026-12-06", help="date the prediction is made (default: table build date)")
    args = ap.parse_args()
    as_of = date.fromisoformat(args.as_of)

    rows, _ = _load_market(str(MARKET))
    by_group: dict[str, list] = defaultdict(list)
    for r in rows:
        by_group[r.group].append(r)
    pooled = _percentiles([(min((x.low for x in g if x.low is not None), default=None),
                            max((x.high for x in g if x.high is not None), default=None)) for g in by_group.values()])

    with HOLDOUT.open(newline="", encoding="utf-8") as fh:
        held = list(csv.DictReader(fh))
    stats = {"model": defaultdict(list), "pooled": defaultdict(list)}
    no_prediction = []
    print(f"{'row':6} {'category':26} {'held-out':>12} {'P10-P90':>14} {'inside':>7} {'overlap':>8}")
    for h in held:
        low, high = _num(h["weeks_low"]), _num(h["weeks_high"])
        lo, hi = (low if low is not None else high), (high if high is not None else low)
        middle = (lo + hi) / 2
        out = run(Input(items=[ItemRequest(item_id=f"HOLDOUT-{h['row_id']}", category=h["category"],
                                           description=h.get("subtype") or None)],
                        market_path=str(MARKET), as_of=as_of))
        p = out.result.predictions[0]
        if p.p10_weeks is None:
            no_prediction.append(h["row_id"])
            print(f"{h['row_id']:6} {h['category']:26} {lo:>5g}-{hi:<6g} {'no market data':>14}")
            continue
        for name, (p10, _, p90) in (("model", (p.p10_weeks, p.p50_weeks, p.p90_weeks)), ("pooled", pooled)):
            stats[name]["inside"].append(p10 <= middle <= p90)
            stats[name]["overlap"].append(lo <= p90 and hi >= p10)
            stats[name]["width"].append(p90 - p10)
        print(f"{h['row_id']:6} {h['category']:26} {lo:>5g}-{hi:<6g} {p.p10_weeks:>6g}-{p.p90_weeks:<7g} "
              f"{'yes' if stats['model']['inside'][-1] else 'NO':>7} {'yes' if stats['model']['overlap'][-1] else 'NO':>8}")

    n = len(stats["model"]["inside"])
    print(f"\nHeld-out figures: {len(held)}; predicted: {n}; no market data for the category: {len(no_prediction)}")
    for name, label in (("model", "Predictor (by equipment type)"), ("pooled", "Baseline (all types pooled)")):
        s = stats[name]
        if n:
            print(f"{label:32} inside P10-P90 {sum(s['inside'])}/{n} ({sum(s['inside']) / n:.0%}), "
                  f"overlap {sum(s['overlap'])}/{n} ({sum(s['overlap']) / n:.0%}), "
                  f"median width {statistics.median(s['width']):.1f} weeks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
