# Post-Award Auditor Sample Data

All files in this folder are synthetic ("written by us") for testing and demoing
`agents/post_award_auditor/agent.py` (Expert 8):

- `clean/`: Matching Purchase Order, Order Acknowledgment, Delivery Receipt, and Invoice for `SWGR-480V-01` (must return `approved` / `approve_payment`, `needs_human=False` — proves zero over-flagging).
- `sneaky/`: Same PO against a sneaky Order Acknowledgment (model swap `CLP-SG2000C -> CLP-SG2000A`, +3.5% copper surcharge, +42-day ship slip, ARO -> drawing approval clock shift, FOB downgrade, 5yr -> 1yr warranty cut) and a sneaky Invoice (short-shipped 1 of 2 units but billed 2, unapproved freight & expediting line).
