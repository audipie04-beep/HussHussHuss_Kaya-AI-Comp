# Spec compliance answer key (independent)

`cases.json` is a labeled answer key for the spec compliance agent. It covers the project spec `data/spec/spec.pdf` (14 requirements) checked against five datasheets: the three synthetic ones (`data/datasheets/vendor_a.pdf` to `vendor_c.pdf`) and the two real public catalogs in `data/datasheets/real/`.

## Who wrote it

The labels were written by an independent assistant that had **not** seen the spec compliance agent's code, prompts or outputs, nor the script that generated the synthetic PDFs. It read only `agents/spec_compliance/eval.py` (for the case format and scoring), `shared/schemas.py`, and the input example in the top-level README, then labeled each requirement by reading the PDFs.

Disclosure: while learning the bid format, the tester read `data/bids/case_05/input.json`, which contains the verdicts the agent had earlier returned for vendors A to C (A fails, B passes, C needs_review). The labels here were made from the documents, and they differ from those for B and C (see below).

## Score the agent

```
PYTHONPATH=. .venv/bin/python3.14 -m agents.spec_compliance.eval data/spec/eval/cases.json
```

This runs the agent on all five datasheets (it calls the AI model) and prints verdict accuracy and requirement-check accuracy.

## Format

Each case has the fields `eval.py` reads (`case_id`, `description`, `input`, `expected_verdict`, `expected_topics`) plus a `labels` list that `eval.py` ignores. `labels` holds, for every one of the 14 requirements: the status, the spec page and exact quote, the datasheet page(s) and exact quote(s) (empty when the datasheet says nothing), a note, `scored`, and `also_defensible`. Every quote was checked by a script against the text of the cited PDF page (spacing ignored).

Topic names are the spec's own labels in snake_case (`system_voltage`, `main_bus_material`, `arc_flash_maintenance_switch`, ...). `eval.py` matches them to the agent's finding topics by whole words, so `voltage` or `bus_material` from the agent also match.

## Labeling rules

- **complies**: the datasheet states it, or states a listed standard that requires it (for example, UL 1558 metal-enclosed switchgear is dead-front by construction; a 480Y/277V 4-wire rating is a solidly grounded wye application).
- **deviates**: the datasheet states something that conflicts with the spec, including a required feature offered only as an optional add-on in a product submittal.
- **missing**: the datasheet does not address the requirement at all.
- **unclear**: the requirement is addressed, but a required part of it is not stated or the wording is ambiguous.
- **Verdict**: any `deviates` means `fails`; otherwise any `unclear` or `missing` means `needs_review`; otherwise `passes`.
- **Scored vs not scored.** `eval.py` accepts only one status per requirement. A requirement is put in `expected_topics` (scored) only when one status is clearly best. When `complies` and another status are both defensible, it is left out of `expected_topics` and kept in `labels` with `scored: false`, the leaning status, and the alternatives. When the only question is which problem status fits (for example `deviates` vs `unclear`), it is scored with the better label and the alternative is listed in `also_defensible`, so a reader of the misses can judge them.

## Verdicts

| Case | Datasheet | Verdict | Scored / labeled | Main reasons |
| --- | --- | --- | --- | --- |
| `spec_vendor_a` | vendor_a.pdf (synthetic) | fails | 13 / 14 | Aluminum bus (spec: not acceptable); 3-year warranty from shipment vs 5 years from commissioning; ERMS only optional; seismic missing |
| `spec_vendor_b` | vendor_b.pdf (synthetic) | needs_review | 14 / 14 | Everything complies except that drawout breakers are never stated |
| `spec_vendor_c` | vendor_c.pdf (synthetic) | fails | 10 / 14 | Modbus TCP/IP only via optional module (spec: native); warranty missing; "UL 1558 ... compliant", not "listed" |
| `spec_real_siemens_wl` | real/siemens_wl.pdf | needs_review | 10 / 14 | Catalog; no product warranty; IBC seismic available but category D not stated |
| `spec_real_abb_reliagear` | real/abb_reliagear_lv_sg.pdf | needs_review | 11 / 14 | Bulletin does not address UL 1558 / C37.20.1, metering, seismic, testing or warranty; bus conductor material not stated |

## Genuinely debatable points

- **Vendor B verdict.** `needs_review`, because drawout is required by the spec and not stated anywhere in vendor_b.pdf, and UL 1066 / C37.16 do not imply it. `passes` would only follow if drawout were taken as implied.
- **Vendor C verdict.** `fails` under the rule above, because the meter lacks native Modbus TCP/IP. `needs_review` is a defensible alternative because the vendor offers a module that would cure it. This is the most debatable verdict in the file.
- **Vendor C listing.** "Listing: UL 1558 and ANSI C37.20.1 compliant" is labeled `unclear` (compliant is not listed). A reader who trusts the "Listing" heading would say `complies`.
- **Optional features.** For a product submittal (vendor A's ERMS, vendor C's Modbus), "optional" is labeled `deviates`. For the real catalogs, where everything is configured to order, available options are left unscored.
- **Unstated qualifiers.** "Powder coat" (vendor A, vendor C, ABB), "full-length" plating (vendor C, Siemens), "40 C ambient" (vendor C, ABB) and "ANSI C37.16" for breakers (vendor C) are not stated. These lean `complies` and are not scored.
- **ABB disclaimer.** ABB's page 6 says it "makes no representations or warranties" about the document's information. That is not a product warranty, so the warranty is `missing`, not `deviates`.
