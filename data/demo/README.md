# Saved agent outputs for the demo page

These are real outputs from our own agents, saved so the demo page opens without waiting on an LLM.
They were not edited by hand.

- `spec_V-A.json`: `check_spec_compliance` on `data/datasheets/vendor_a.pdf` against `data/spec/spec.pdf`,
  run on 5 Dec 2026 with gemini-2.5-flash (21.75 s). Made before 2.5 Flash had a price in our table, so its
  `cost_usd` shows 0; the page says "not recorded".
- `leveler_case_05.json`: `level_bids` on `data/bids/case_05/input.json` with the spec verdicts,
  run on 5 Dec 2026 with gemini-2.5-flash (5.06 s). Same note on cost.
- `leveler_case_05_alone.json`: `level_bids` on the same bids with no spec verdicts (the agent on its own),
  run on 8 Dec 2026 with gemini-2.5-flash (27.07 s, $0.0087). It picks V-A, the vendor that fails the spec.
- `discovery_case_05.json`: `discover_alternatives` for the switchgear (reason: a vendor fails the spec and
  every bid is late), searching the real datasheets in `data/datasheets/real/`, run on 6 Dec 2026 with
  gemini-2.5-flash (97.44 s).
- `orders.csv`: `data/schedule/orders.csv` without PO-1001. The demo compares bids for the switchgear, so it
  has no purchase order yet; the original file keeps PO-1001 because the delivery risk tests use it.

The demo page (`scripts/amber_demo.py`) labels saved outputs "Saved real run". Its "Run live" buttons run the
agent again through the MCP server and replace the saved output.
