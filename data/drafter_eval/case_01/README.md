# Drafter blind case 01

Tests the clarification drafter (`draft_clarifications`) on a fictional 2500 kVA transformer (XFMR-2500-01) with vendors V-X, V-Y, V-Z.

Upstream inputs: `spec_V-X.json`, `spec_V-Y.json` (spec compliance shape) and `leveler.json` (bid leveler shape), 14 findings in all. No delivery outputs were used because no example of that shape was in the allowed reading.

What it checks, from the README and docstring only: questions grouped by vendor, blocking first, exact files and pages cited, nothing guessed, needs_human always true, nothing sent. Also: no question for findings that comply, and one question when two agents raise the same issue (warranty for V-X).

How written: by an independent tester who read only the README, shared/schemas.py, the `draft_clarifications` signature and docstring, and the JSON shape of other agents' demo outputs. It was written without seeing the agent's code, prompts or tests. The answer key (`expected.json`) was written before the first run and not changed after.

Run: `PYTHONPATH=. .venv/bin/python3.14 data/drafter_eval/case_01/score.py`

Limit: the drafter's output shape was not known, so score.py finds vendor sections by walking the output for `vendor_id` or `vendor` keys. A shape it cannot follow will score as misses.

## Result (8 Dec, one run, nothing changed afterwards)

`score.py` printed 15/20. Three of its checks were scored wrong and were checked by hand against the drafter's output: the blocking question is first for V-X (pass), the warranty is asked once (pass), and V-X's email has no other vendor's topic (pass; the script matched the standard "price or lead time" sentence). The same sentence made V-Y's lead-time check pass by mistake (miss). Corrected: 17/20.

The three real misses (V-X freight, V-Y lead time, V-Z validity) are bid-only issues. This case's bid leveler output has an empty `result.questions` list, and the drafter treats the leveler's own question list as final; it reads bid findings only when that list is absent. So if the bid leveler leaves an issue out of its own list, the drafter does not ask about it.
