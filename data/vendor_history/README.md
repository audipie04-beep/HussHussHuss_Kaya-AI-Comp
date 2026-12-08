# Vendor Past-Performance History (Simulated)

`past_orders.csv` is synthetic ("written by us" / simulated project order history)
read at runtime by `agents/vendor_scorecard/agent.py` (Expert 9).

Columns:
- `po_id`: Purchase order identifier
- `item_id`: Equipment identifier
- `vendor_id`: Supplier ID (`V-A`, `V-B`, `V-C`, `V-NEW`)
- `promised_date`: Promised delivery date (`YYYY-MM-DD`)
- `actual_delivery_date`: Actual site delivery date (`YYYY-MM-DD`)
- `po_price_usd`: Original PO value (USD)
- `final_invoiced_usd`: Final billed amount after change orders/surcharges (USD)
- `spec_issues`: `0` (clean) or `1` (non-conformance / submittal rejection on order)
