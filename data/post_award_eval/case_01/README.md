# post_award_eval case_01

Tests `audit_post_award` on a 2000 kVA transformer PO (Voltara Power Systems LLC, 3 lines): an order acknowledgment (8 planted problems, 2 fine items), a three-way invoice match (7 planted problems, partial invoice and lower price that are fine), and a Rev 0 / Rev 1 spec drift (resolved x2, still failing, regressed, newly failing, dropped, plus one unchanged).

Written blind: the author read only the agent README, `shared/schemas.py` and the tool docstring, never the agent code, its tests or `data/post_award/`. `expected.json` was written before the run. Run: `PYTHONPATH=. .venv/bin/python3.14 data/post_award_eval/case_01/score.py`.

## Result (single run, nothing edited afterwards)
Scorer as written: strict 26/32, alternatives 26/32. Three of the six fails were scorer bugs (keyword "price" missed the field `line:T-ACC`; paid-invoice flag is reported under field `invoice_number`, which tripped both the "already paid" find and the "missing number" no-flag). Corrected: 29/32.
Real misses/false flags: `tax` not flagged on invoice; `incoterms` flagged for "F.O.B. origin" vs "FOB Origin" (README says punctuation is ignored); ack `po_number` reported as not quoted because the ack labels it "Customer PO Number:" (label variant not listed in README).

## After the run (team note, 8 Dec)

The result above is the agent before any change. Checked by hand against its output: 29/32 is right (the script's 3 extra fails were scoring errors). The three real misses (tax with no tax line on the PO, "F.O.B." punctuation, the `Customer PO Number:` label) were then fixed in the agent and covered by a unit test. This case now passes those checks, but it is no longer blind for them.
