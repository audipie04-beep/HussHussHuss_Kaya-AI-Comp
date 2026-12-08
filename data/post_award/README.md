# Post-award sample documents (synthetic)

Every file here was written by team HussHussHuss for testing and the demo. The supplier (Meridian Switchgear, V-C), the model numbers and the PO are fictional. They continue the demo story: the bid leveler picks Vendor C in bid case 5 (`data/bids/case_05/vendor_c.txt`), and the buyer issues PO-2026-0481 for its switchgear ($189,900) plus the factory startup it quoted as an extra ($5,400).

- `clean/`: the PO, and an order acknowledgment, delivery receipt and invoice that all agree with it. The acknowledgment words the warranty differently ("Two (2) years") but it is the same length. Expected: approved, approve payment, nothing for a person.
- `sneaky/` (uses `clean/po.txt` as the PO): the acknowledgment swaps the model (`MRD-480-2000-AL`), adds a $6,646.50 copper surcharge, moves the ship date 42 days, lengthens the lead time from 30 to 36 weeks, changes shipping to FOB Factory with freight extra, cuts the warranty from 2 years to 1, and asks 50% with order instead of 25%. The invoice bills the startup that the receipt shows was not done yet ($5,400), an expediting fee not on the PO ($1,500) and freight ($2,800). Expected: dispute, $6,646.50 price change in the acknowledgment, $9,700 of the invoice in question.

Line items use a plain table row (`code  description  qty  unit price  amount`); the agent also reads `LINE: code | description | qty=.. | unit=$.. | total=$..`.
