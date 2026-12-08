# Vendor trust scorecard (agent 9, `score_vendors`)

Scores each supplier 0 to 100 from the buyer's own past purchase orders, and warns when the bid leveler's pick has a poor or missing record. Rules only, no AI model. Written by Kasak; reviewed and extended by the team.

## Inputs

- `history_path` (required): CSV of past orders; columns in `data/vendor_history/README.md`.
- `as_of` (optional, `YYYY-MM-DD`): open orders more than 7 days past their promised date by then count as late, with days late so far.
- `vendor_ids` (optional): score only these suppliers.
- `recommended_vendor_id` or `bid_leveler_output` (optional): the pick to cross-check.

## Score

100 minus three capped penalties:
- lateness, up to 45: 30 x share of late orders, plus 0.25 x average days late (capped at 60 days). An order is late when it arrives more than 7 days after its promised date.
- price creep, up to 35: 3.5 x average percent billed above the PO, after subtracting `approved_changes_usd`.
- spec issues, up to 20: 20 x share of orders with a spec issue.

80 or more is `trusted`, 60 to 80 `caution`, under 60 `high_risk`. Fewer than 2 rated orders is `insufficient_history`. The weights are the team's choice, not an industry standard; change them in `CONFIG`.

Every vendor's finding cites the CSV rows it used. A date that isn't `YYYY-MM-DD` is sent to a person, never guessed. If the recommended vendor is rated caution or high risk, or has no history, the output goes to a person.

## Limits

The demo's history file is simulated. A few orders say little about a supplier; the score does not weight recent orders more.

Blind test (`data/vendor_scorecard_eval/case_01/`, 6 fictional suppliers and 24 orders by an independent assistant that had not seen this code, scores worked out by hand from this README): 38/40 checks strict, 40/40 counting the alternatives written down before the run. Every score matched the hand calculation to 0.1. The two strict misses were labels this README doesn't fix: a caution vendor's finding is `unclear` (the key said `deviates`), and a pick with no history is tier `insufficient_history` (the key said `no_history`).
