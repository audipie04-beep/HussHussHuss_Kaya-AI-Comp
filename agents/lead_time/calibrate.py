"""Choose how much to widen the market-based P10-P90, using data/lead_times/market.csv only.

Leave one source out: for each original source in the market table, remove all its figures, predict
each of them from the remaining sources exactly as the agent does for a market-only estimate, and check
whether the figure's middle is inside P10-P90. Repeat for each value of the log-normal spread
(agent._percentiles(spread=...)) and pick the smallest spread that puts at least 80% of the left-out
figures inside P10-P90. holdout.csv is never read here, so the eval stays a fair check.

Run: python -m agents.lead_time.calibrate [--as-of YYYY-MM-DD] [--target 0.8]
"""

from __future__ import annotations

import argparse
import statistics
from datetime import date
from pathlib import Path

from agents.lead_time.agent import CONFIG, _load_market, _market, _percentiles, _ratings

ROOT = Path(__file__).resolve().parents[2]
MARKET = ROOT / "data" / "lead_times" / "market.csv"


def left_out_cases(as_of: date) -> list[tuple[str, float, list[tuple[float | None, float | None]]]]:
    """(row_id, middle of the figure, source ranges the agent would mix) for each figure we can predict."""
    rows, _ = _load_market(str(MARKET))
    cases = []
    for r in rows:
        rest = [x for x in rows if x.group != r.group]
        rating = _ratings(f"LOO-{r.row_id} {r.subtype}")  # as the eval does: item id + subtype as description
        market = _market(r.category, rest, as_of, rating)
        if market is None:
            continue  # no other source for this category
        lo, hi = (r.low if r.low is not None else r.high), (r.high if r.high is not None else r.low)
        cases.append((r.row_id, (lo + hi) / 2, market.group_ranges))
    return cases


def coverage(cases, spread: float) -> tuple[float, float]:
    """Share of left-out figures inside P10-P90, and the median P10-P90 width."""
    inside, widths = 0, []
    for _, middle, ranges in cases:
        p10, _, p90 = _percentiles(ranges, spread)
        inside += p10 <= middle <= p90
        widths.append(p90 - p10)
    return inside / len(cases), statistics.median(widths)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default="2026-12-06", help="date the prediction is made (default: table build date)")
    ap.add_argument("--target", type=float, default=0.8, help="share of left-out figures to hold (default 0.8)")
    args = ap.parse_args()
    cases = left_out_cases(date.fromisoformat(args.as_of))
    rows, _ = _load_market(str(MARKET))
    print(f"Market figures: {len(rows)}; predictable with their own source left out: {len(cases)}")
    print(f"{'spread':>7} {'inside P10-P90':>15} {'median width':>13}")
    chosen = None
    for step in range(0, 101, 5):  # steps of 0.05, then 0.01 below the first that reaches the target
        spread = step / 100
        share, width = coverage(cases, spread)
        print(f"{spread:>7.2f} {share:>14.0%} {width:>10.1f} wk")
        if share >= args.target:
            chosen = spread
            break
    if chosen is None:
        print(f"\nNo spread up to 1.00 reaches {args.target:.0%}.")
        return 1
    for step in range(round(chosen * 100) - 4, round(chosen * 100)):
        spread = step / 100
        share, width = coverage(cases, spread)
        print(f"{spread:>7.2f} {share:>14.0%} {width:>10.1f} wk")
        if step >= 0 and share >= args.target:
            chosen = spread
            break
    share, width = coverage(cases, chosen)
    inside = round(share * len(cases))
    print(f"\nChosen spread: {chosen:.2f} (smallest reaching {args.target:.0%}): {inside}/{len(cases)} "
          f"({share:.0%}) left-out market figures inside P10-P90, median width {width:.1f} weeks.")
    current = CONFIG["market_spread"]
    print(f"agent.CONFIG['market_spread'] is {current:.2f}" +
          ("" if abs(current - chosen) < 1e-9 else f"; set it to {chosen:.2f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
