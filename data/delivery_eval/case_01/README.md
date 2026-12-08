# Delivery risk blind case 01

A blind test for the delivery risk agent (`check_delivery_risk`). The case and its answer key (`expected.json`) were written by an independent AI assistant that had not seen the agent's code (`agents/delivery_risk/`), its tests or any saved output. The only sources were the repo README (the "Run an agent" section, the delivery risk CSV columns and the paragraph on checking bids) and the sample files in `data/schedule/`. Every date was worked out by hand (checked with Python's `datetime`, not with the agent), and the key was fixed before the agent was run. It has not been changed since.

Items and suppliers are fictional. "Today" is 2026-12-06.

## What it tests

| Item | Trap | Expected |
|---|---|---|
| SWGR-15KV-01 | Even the earliest arrival (2027-01-19) is after need-by (2027-01-15) | high, 32 days late, to a person |
| UPS-750KVA-01 | Only the slow end is late (2027-03-18 vs 2027-03-01) | medium, 17 days late, to a person |
| PDU-400A-01 | Comfortably on time (80 days of slack) | low |
| CRAH-30T-01 | PO with both lead-time cells blank | unknown, to a person |
| BUSWAY-4000A-01 | On the schedule, no PO | unknown, to a person |
| ATS-1200A-01 | Cancelled PO-3006 would look on time; the active PO-3007 is 15 days late at the slow end | medium, PO-3006 must not appear |
| GEN-2MW-01 | Received 2026-12-01, before need-by; the computed window alone would look 24 days late | low, arrival = received date |
| CHILLER-500T-01 | Order date 2026-12-20 is after today; arrival counts from the order date | low |
| FIRE-PANEL-01 | Latest arrival is exactly the need-by date | low (on time) |

## Conventions (where the README is silent)

- Arrival: `order_date + lead_time_weeks × 7 days` (min gives the earliest, max the latest).
- Days late: worst case, `arrival_latest − need_by`, and 0 when on time; null when the arrival is unknown.
- Arriving on the need-by date is on time.
- Risk: high if even the earliest arrival is after need-by; medium if only the latest is ("may be late", from the README's bid paragraph); low if the latest arrival is on or before need-by, or if the item was received by need-by; unknown if there is no active PO or no lead time.
- To a person: high, medium and unknown. The README gives the handoff rule only for bids, so this is an assumption.
- `status` values other than `cancelled` (`open`, `received`) are active rows. A `received_date` makes both arrival dates equal to that date.

`expected.json` also lists other conventions accepted by the adjusted score, fixed before the run: a signed days-late value (negative = slack) or null when on time; days late counted from the earliest arrival; the computed window for a received item; other spellings of the risk labels; and either answer on whether a medium item goes to a person.

## Score

```bash
PYTHONPATH=. .venv/bin/python3.14 data/delivery_eval/score.py data/delivery_eval/case_01
```

Scores `result.items` (arrival dates, `days_late`, `risk`) and the finding's `needs_human` for each item (5 fields × 9 items), plus one check that the cancelled PO is left out: 46 checks.

First run (2026-12-08, today = 2026-12-06): **strict 40/46, convention-adjusted 45/46.**

- PDU-400A-01, CHILLER-500T-01, GEN-2MW-01: `days_late` is −80, −38 and −45. The agent reports signed slack, not 0. That is a convention difference, and the values are correct.
- UPS-750KVA-01, ATS-1200A-01: medium items are not sent to a person (`needs_human` false). The key sends them; this is a policy difference that was pre-registered as acceptable.
- FIRE-PANEL-01: the agent says medium; the key says low. The agent adds a rule that is not in the README: medium when the latest arrival is within 14 days of need-by (its output says so). The dates and `days_late` (0) match. This was not pre-registered, so it counts as a miss in both scores. It is a design choice, not a date error.

All 18 arrival fields match the key (12 computed dates, 2 equal to the received date, 4 null). The blank lead time and the missing PO are reported as unknown and sent to a person, and the cancelled PO is ignored.
