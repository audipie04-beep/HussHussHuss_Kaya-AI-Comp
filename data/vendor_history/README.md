# Vendor past-performance history (simulated)

`past_orders.csv` is **simulated sample data** written by the team to demonstrate `agents/vendor_scorecard` (agent 9). It is not a record of any real company. V-A, V-B and V-C are the fictional bidders of bid case 5; V-NEW is a supplier with one order.

In real use this file is the buyer's own export of past purchase orders.

Columns:
- `po_id`, `item_id`, `vendor_id`
- `promised_date`, `actual_delivery_date` (`YYYY-MM-DD`; leave `actual_delivery_date` blank for an order not delivered yet)
- `po_price_usd`: the original PO value
- `final_invoiced_usd`: what was finally billed
- `approved_changes_usd` (optional): change orders the buyer asked for and approved, which are not counted as price creep
- `spec_issues`: `0` (clean) or `1` (non-conformance or rejected submittal on that order)

Built to show: V-B is reliable, V-A is late and bills extra (and has one open order past due on 2026-12-06), V-C is mostly reliable with one late order, and V-NEW has too little history to rate.
