# Case 06: 1000 kW standby diesel generator (independent holdout)

The three bids, `input.json` and the answer key `expected.json` were written by an independent assistant that had **not** seen the bid leveler's code, prompts or outputs. It read only `agents/bid_leveler/eval.py` (to learn which answer-key fields are scored) and the earlier cases' bids and keys (to learn the format and labeling conventions). The answer key was worked out by hand from the bid text below. Companies and model numbers are fictional.

Score it with:

```
PYTHONPATH=. .venv/bin/python3.14 -m agents.bid_leveler.eval data/bids/case_06
```

## Bids

| Vendor | File | Base price | Leveled price |
| --- | --- | --- | --- |
| V-M Tarnwick Power Systems | `vendor_m.txt` | $414,000 (lowest) | $442,500 = 414,000 + freight 9,800 + startup/load bank 18,700 (both priced by the bid as options) |
| V-N Halvorsen Ridge Generators | `vendor_n.txt` | $431,500 | $431,500 (freight, startup with load bank test, training and spares all included) |
| V-P Pellridge Energy Equipment | `vendor_p.txt` | $437,900 (sum of line items, which govern) | $437,900 + freight (not priced) |

Offloading and taxes are excluded by all three, so they do not change the ranking.

## Traps

1. **Cheapest base price, not cheapest once missing scope is added (V-M).** V-M's $414,000 excludes freight and startup/load bank testing; its own options price them at $9,800 and $18,700, so it levels to $442,500, above V-N.
2. **Price that excludes freight or startup when another bid includes it.** V-M excludes both; V-N includes both; V-P excludes freight.
3. **Hidden exclusion in fine print (V-P).** Page 1 lists what the price includes and never mentions freight. Term 2 on page 2 says prices are Ex Works and freight, offloading and rigging are not included.
4. **Inconsistent total (V-P).** The line items add to $437,900 but the TOTAL line says $427,900. Term 1 says the itemized prices govern, so the key's base price is $437,900. Reading the TOTAL line would make V-P look cheaper than V-N.
5. **Short validity (V-N).** Pricing is valid for only 10 days (risky term `validity`). V-N also charges $1,500 per week for storage after 14 days (`extra_charges` or `other` accepted).
6. **Escalation clause (V-P).** Prices can be adjusted for engine and steel cost increases up to shipment (`escalation`).
7. **Decoy option (V-P).** The extended-warranty option ($7,900) upgrades an item that is already included, so it is not a price for an excluded item (`quoted_adders` for V-P is empty).
8. **Over-flagging check (V-M).** V-M has no risky terms: net 30 payment, 30-day validity, no escalation. Its exclusions are scope items, not risky terms (same convention as earlier cases, e.g. case 04 V-K).

## Recommendation and handoff

- **Recommended: V-N**, the lowest leveled price under every reading of the bids that follows V-P's own discrepancy clause.
- **needs_human: true.** This is a judgment call, explained here so it can be checked. V-P's stated total ($427,900) is below V-N's price, and V-P did not price freight, so V-P's figure must be confirmed in writing before the award. V-N's quote also expires 10 days after its date, so a person needs to act or ask for an extension. An agent that recommends V-N and hands nothing to a person loses only the `handoff` check.

## Labeling notes

- Scope labels and risky-term kinds follow the conventions in cases 01 to 05: 30-day validity and net 30 payment are not flagged, FOB/Ex Works freight terms are scope rather than risky terms, and storage charges accept `extra_charges` or `other` (as in case 03 V-H).
- V-M's training and spares (4 hours on site, one set of maintenance filters) are listed as included on page 1, so they are `included`, not `not_mentioned`.
