# vendor_scorecard blind case 01

Tests: reliable supplier with early deliveries and a 1-day-late order inside the grace period; often-late supplier with a delivery exactly 7 days late (not late) ; price creep partly covered by approved changes plus a spec issue; an open order 30 days overdue and an open order not yet due (as_of 2026-12-01); a single-order supplier; a non-ISO date (`11/03/2026`) that must go to a person; cross-check for a caution vendor, a vendor with no history, and a trusted control.

Written without seeing the agent's code, its tests or its sample CSV. Only the two READMEs, shared/schemas.py and the `score_vendors` docstring were read. Key computed by hand before any run. Run: `PYTHONPATH=. .venv/bin/python3.14 data/vendor_scorecard_eval/case_01/score.py`

## Hand calculations (score = 100 - lateness - creep - spec)
- V-NORTE: days late -0,-2,0,-4,+1, none above 7. Late 0, on-time 100%, creep 0, spec 0. Score 100.0 trusted.
- V-BRIGHT: days late 20,10,12,15,7,0. Late is more than 7, so 7 is on time: 4 late of 6. On-time 33.3%. Lateness = 30 x 4/6 = 20, plus 0.25 x avg days late over late orders (20+10+12+15)/4 = 14.25 -> 3.5625. Score 76.4375 = 76.4 caution. Alternative: average over all orders = 64/6 = 10.667 -> 2.667, score 77.3.
- V-COBALT (all POs 10000, so average of percents equals total percent): net creep = (invoiced - PO - approved)/PO: 5%, 0%, 8%, 10%. Mean 5.75% x 3.5 = 20.125. Spec 1 of 4: 20 x 0.25 = 5. Score 74.875 = 74.9 caution. All on time.
- V-DUNMORE: 3 delivered on time, PO-D4 open and due 2026-11-01, 30 days past as_of, so late; PO-D5 due 2026-12-10, not due. Primary reading: not-due order is not rated, 4 rated, 1 late: on-time 75%, lateness = 30 x 0.25 = 7.5 + 0.25 x 30 = 7.5. Score 85.0 trusted. Open overdue 1, days late so far 30.
- V-EVER: 1 order, fewer than 2 rated: insufficient_history, no score.
- V-ZEPHYR: PO-Z3 has date `11/03/2026` (could be 3 Nov or 11 Mar), must go to a person. Two clean on-time rows left: 100.0 trusted.
- Cross-checks: recommend V-BRIGHT -> caution, warning, needs_human. Recommend V-GHOST (no rows) -> warning, needs_human. Control: V-NORTE -> trusted, no warning.

## Acceptable alternatives (README leaves open)
- Average days late over all orders instead of late orders only: V-BRIGHT 77.3. Over all rated orders for V-DUNMORE: 90.6 or 92.5.
- Whether a not-due open order is rated: V-DUNMORE on-time 80%, score 86.5 (or 92.5), late orders 0 if the open overdue order is not counted in "late orders".
- V-ZEPHYR may instead be insufficient_history with no score if the bad row is withheld from the vendor.
- Tier label for an unknown recommended vendor: any of no_history, none, unknown, insufficient_history, not_found, null (alternatives-accepting only).
- Finding status for a caution vendor: strict deviates, alternatives any status other than complies (the schema does not say which).
- Not open: the 7-day boundary ("more than 7 days") and netting approved changes; no alternative accepted.

## Result (one run, nothing changed afterwards)
Strict 38/40, alternatives-accepting 40/40. Misses under strict were label choices only: V-BRIGHT finding status was `unclear` (key wanted `deviates`) and the unknown-vendor tier was `insufficient_history` (key wanted `no_history`). The README does not specify either, so both are key choices, not agent errors. All scores matched the hand arithmetic exactly. Scorer note: field names for vendors[] were guessed by substring and all resolved.
