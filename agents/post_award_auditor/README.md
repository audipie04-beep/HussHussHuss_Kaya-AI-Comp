# Post-award auditor (agent 8, `audit_post_award`)

Checks what a supplier sends after award against the signed purchase order. Rules only, no AI model. Written by Kasak; reviewed and extended by the team.

## Inputs (any one check, or all three)

| Check | Give | What it checks |
| --- | --- | --- |
| Order acknowledgment | `po_path`, `acknowledgment_path` | PO number and supplier; model number; line quantities and unit prices; total; surcharges or adders not on the PO; ship date; lead time (weeks, and whether the clock starts at order or at drawing approval); shipping terms; warranty length; payment terms. A PO term the acknowledgment leaves out is reported as **not confirmed**. |
| Three-way invoice match | `po_path`, `receipt_path`, `invoice_path`, optional `paid_invoice_ids` | PO number and supplier on the invoice and receipt; billed <= received <= ordered for each line; unit prices; line and grand-total arithmetic; lines, surcharges and freight not on the PO; tax added; invoice already paid; missing invoice number. Returns `approve_payment`, `hold_payment` or `dispute`. An invoice whose lines or total can't be read is held, never approved. |
| Revision drift | `rev0_spec_output` + `rev1_spec_output` (or `_path`) | Each spec requirement: resolved, still failing, regressed, newly failing (new in Rev 1 and failing), or dropped (not checked in Rev 1). |

`vendor_id` and `item_id` are optional; the supplier name is read from the documents.

## Document format

Text or PDF. Fields come from `Label: value` lines (for example `PO Number:` or `Customer PO Number:`, `Vendor:`, `Model Number:`, `Ship Date:`, `Lead Time:`, `Incoterms:`, `Warranty:`, `Payment Terms:`, `Freight:`, `Tax:`, `Total Price:`, `Invoice Number:`, and surcharge labels such as `Copper Surcharge:`). Line items are table rows `code  description  qty  unit price  amount`, or `LINE: code | description | qty=1 | unit=$10.00 | total=$10.00`. Dates must be `YYYY-MM-DD`; any other date format is sent to a person, never guessed.

## Limits

- It reads labeled fields and table rows. A scanned invoice, or one laid out in a way it can't read, is held for a person rather than approved.
- Shipping and payment terms are compared word for word (case and punctuation ignored), so a reworded but equivalent term is flagged for a person to confirm.
- Tested on the synthetic documents in `data/post_award/` and 12 unit tests.
- Blind test (`data/post_award_eval/case_01/`, a transformer order written by an independent assistant that had not seen this code): 29/32 checks on the one run. The three misses were tax on an invoice whose PO has no tax line (not flagged), "F.O.B. origin" read as different from "FOB Origin", and the label `Customer PO Number:` not read. All three were fixed after the run and now have a unit test; the case has not been rerun blind.
