# HussHussHuss: Kaya AI Grand Challenge (Track 03, Vertical Agents)

Nine procurement specialist agents that Kaya's agent Amber can call over MCP. Each one does one job and works on its own from project documents. It also takes the other agents' outputs when they exist, so together they check a whole equipment package: the spec, the bids, lead times, delivery, the schedule, supplier questions and alternatives.

Every answer is JSON in one shared format (`shared/schemas.py`). It cites the exact document, page (or CSV line) and quote it came from, and the quote is checked against the document. Every answer has a confidence score and goes to a person when the agent is not sure. No agent invents vendors, products, model numbers or sources.

## The agents

| # | Agent (MCP tool) | What it does | On its own it reads | Also uses, when they exist | AI model |
| --- | --- | --- | --- | --- | --- |
| 1 | Spec compliance (`check_spec_compliance`) | Checks a vendor datasheet against every spec requirement: complies, deviates, missing or unclear, citing both documents | spec PDF, datasheet PDFs | | Gemini 2.5 Flash |
| 2 | Bid leveler (`level_bids`) | Puts bids on the same scope, prices what each one leaves out, finds risky terms and recommends a bid with reasons | bid files (PDF or text) | spec verdicts and datasheets from 1 | Gemini 2.5 Flash |
| 3 | Lead-time predictor (`predict_lead_time`) | Gives a P10/P50/P90 lead-time range and what drives it, and checks vendor quotes against the market | item list, public market table | quoted lead times from 2 | none |
| 4 | Delivery risk (`check_delivery_risk`) | Compares when each item arrives with when it is needed, for placed orders and for bids | purchase orders, need-by dates | the bids and the pick from 2 | none |
| 5 | Schedule impact (`simulate_schedule_impact`) | Critical path plus Monte Carlo: the chance each milestone is on time, and the item driving any delay | project activities | arrival windows from 4 | none |
| 6 | Clarification drafter (`draft_clarifications`) | Turns missing, unclear and contradictory items into supplier emails for the buyer to approve | findings from other agents (live or saved JSON) | findings from 1, 2 and 4 | none |
| 7 | Product discovery (`discover_alternatives`) | Finds real equivalent products in a local datasheet catalog and runs agent 1 on each one | spec PDF, catalog PDFs | the failed vendor from 1, lateness and need-by date from 4 | Gemini 2.5 Flash (through agent 1) |
| 8 | Post-award auditor (`audit_post_award`) | After award: checks the order acknowledgment and the invoice against the signed PO (terms left out, model swaps, surcharges, slips, warranty cuts, billed but not received, charges not on the PO) and says approve, hold or dispute payment | PO, order acknowledgment, delivery receipt, invoice | spec outputs for two submittal revisions | none |
| 9 | Vendor trust scorecard (`score_vendors`) | Scores each supplier 0-100 from the buyer's past orders (late deliveries, open orders past due, price creep beyond approved changes, spec issues) and warns about a risky pick | past purchase orders (CSV) | the pick from 2 | none |

`run_procurement_chain` runs them all in order, each output feeding the next, and returns a one-page decision memo with a linked audit trail. Cost and time per run: see [Model and cost](#model-and-cost).

## Try it

After [Setup](#setup):

```bash
python scripts/amber_demo.py      # demo dashboard at http://127.0.0.1:8765
python mcp_server.py              # the MCP server Amber connects to (stdio)
```

The dashboard calls the agents through the MCP server. Press **Run all agents**, or run any agent on its own. Agents 1, 2 and 7 call Gemini, so for them the page can load a saved real run (from `data/demo/`, not edited) or run them live with your key. The other agents run live every time. **How agents connect** cuts one link at a time and runs the downstream agent again without that input. For a deployment that sends no data to a cloud AI service, see [Private deployment](#private-deployment).

## Each agent works on its own, and better together

Kaya's brief asks for specialists that each work on their own and whose outputs feed each other. Every upstream input is optional: without it an agent still answers from its own documents, and says what it could not check. Measured on the demo package (480V switchgear, `data/bids/case_05`), cutting one link at a time:

| Link | With it | Without it |
| --- | --- | --- |
| 1 Spec → 2 Bids | V-C recommended ($200,048 leveled); V-A left out because it fails the spec | V-A recommended ($186,984): the vendor that fails the spec would win |
| 2 Bids → 3 Lead time | each vendor's quoted lead time checked against the market: all 3 within it | no quotes: a market-only range of 14.4 to 60.6 weeks, sent to a person |
| 2 Bids → 4 Delivery | all 3 switchgear bids checked: 115, 129 and 143 days late | only placed orders checked; the switchgear has none yet |
| 4 Delivery → 5 Schedule | "Permanent power energized": 0% chance on time, likely 125 days late | 100% on time: it can only assume planned delivery dates |
| 1, 2, 4 → 6 Emails | 12 supplier questions | 8 without spec, 7 without bids, 9 without delivery |

The demo dashboard shows the same thing live: cut a link and the downstream agent runs again without it. Product discovery (7) uses agents 1 and 4 to decide why it is searching and by when the product is needed.

## Accuracy

"Blind" below means the test documents and answer keys were written by an independent AI assistant that had not seen the agent's code, prompts or outputs, and the agent was run on them once, with no changes before or after. The practice scores use cases we wrote while building the agents, so they are less telling.

| Agent | Test | Result |
| --- | --- | --- |
| 1 Spec compliance | Blind: 5 datasheets (3 synthetic, the real Siemens WL and ABB ReliaGear), every requirement labeled from the documents (`data/spec/eval/`) | 3/5 verdicts and 45/58 requirements right. Vendor B: it said passes, the key says needs review (drawout breakers are never stated). Vendor C: it said needs review, the key says fails (Modbus only through an optional module; the key's author calls this one debatable). 1 quote not found in its document, so it went to a person |
| 2 Bid leveler | Blind: case 6, a 1000 kW generator with 7 traps | 80/81 checks right; it took one bid's stated total instead of its itemized prices, and still made the right pick and sent it to a person |
| 2 Bid leveler | Practice: cases 1-5 | 211/212 facts, 183/183 quotes found in the bids (details below) |
| 3 Lead-time predictor | 19 published figures held out from its market table | 15/19 (79%) fall inside its P10-P90 range, close to the 80% honest ranges should hold (was 11/19, 58%, before we calibrated how wide ranges are, using the market table only). The price: wider ranges (median 101 weeks, was 57) |
| 4 Delivery risk | Blind: 9 data-center items with hand-worked arrival dates (late, partly late, on time, blank lead time, no PO, cancelled and replacement PO, received, future order date, arrival exactly on the need-by date) (`data/delivery_eval/`) | 45/46 checks (40/46 strict; 5 differences were conventions written down before the run, such as reporting slack as negative days late). All 18 arrival dates right. One real difference: it calls an item medium risk when its latest arrival is within 14 days of need-by, a buffer the README didn't mention |
| 5 Schedule impact | 2 schedules with answers worked out by hand by someone who hadn't read the code | 35/35 checks |
| 6 Clarification drafter | Blind: a 2500 kVA transformer, 3 fictional vendors, 14 findings from the spec checker and bid leveler (`data/drafter_eval/`) | 17/20 checks: every spec gap asked to the right vendor, blocking question first, a duplicate asked once, nothing on compliant items, nothing sent. The 3 misses are bid-only issues (freight, lead time, quote validity): the test's bid output had an empty question list, and the drafter takes the bid leveler's own question list as final. If the bid leveler leaves an issue out of its list, the drafter does not ask about it. (The test's script printed 15/20; 3 of its checks were scored wrong, checked by hand) |
| 7 Product discovery | Blind: its saved case 5 run against the same answer keys for the two real datasheets it checked | both verdicts right ("needs review", so no full match); 16/21 requirements agree. It said "complies" in 3 places the key says "unclear", and missed the applicable-standards requirement |
| 8 Post-award auditor | Blind: a transformer order with 8 problems planted in the acknowledgment and 7 in the invoice, things that must not be flagged, and two submittal revisions (`data/post_award_eval/`) | 29/32 checks: every planted problem but one found, no approval, all revision changes right. Misses: tax on an invoice whose PO has no tax line, and two false flags ("F.O.B. origin" vs "FOB Origin"; the label "Customer PO Number" not read). All three fixed after the run, not yet retested blind. (The test's script printed 26/32; 3 of its checks were scored wrong, checked by hand) |
| 9 Vendor trust scorecard | Blind: 6 fictional suppliers, 24 past orders with edge cases (a delivery exactly 7 days late, open orders overdue and not yet due, approved changes, one order only, a bad date), scores worked out by hand from its README (`data/vendor_scorecard_eval/`) | 38/40 checks strict, 40/40 with the alternatives written before the run; every score matched the hand calculation. The 2 strict misses were labels the README leaves open. The demo's order history is simulated, and the weights are the team's choice |

Every quote in every output is checked against its document; one that can't be found is flagged for a person, never passed off as true.

## Setup

Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Get a free Gemini API key at https://aistudio.google.com/apikey and put it in `.env` as `GEMINI_API_KEY=...`. Each person uses their own key. Never commit `.env` or paste the key in the repo.

Run the tests with `python -m pytest tests agents` (the bid leveler is scored with its own eval; see Bid leveler accuracy).

## Run an agent

From the repo root, write an input JSON file and pass it to your agent:

```bash
python -m agents.spec_compliance.agent input.json
python -m agents.bid_leveler.agent input.json
python -m agents.delivery_risk.agent input.json
```

Example inputs:

```json
{"item_id": "SWGR-480V-01", "vendor_id": "V-A",
 "spec_path": "data/spec/spec.pdf", "product_paths": ["data/datasheets/vendor_a.pdf"]}
```

```json
{"item_id": "SWGR-480V-01",
 "bids": [{"vendor_id": "V-A", "path": "data/bids/vendor_a.pdf"},
          {"vendor_id": "V-B", "path": "data/bids/vendor_b_rev0.pdf", "revision": 0},
          {"vendor_id": "V-B", "path": "data/bids/vendor_b_rev1.pdf", "revision": 1}],
 "spec_verdicts": {"V-A": "fails", "V-B": "passes"},
 "allowance_rates": {"freight": 0.05}}
```

For the bid leveler, `revision` and `allowance_rates` are optional. `spec_verdicts` takes the spec compliance agent's `result.verdict` for each vendor (`passes`, `fails` or `needs_review`; anything else is rejected). A vendor that fails is left out of the ranking; one that needs review is flagged if it could still win. Optional `spec_questions` takes that agent's `result.gaps[].question` list for each vendor; they are added to the email drafted for that vendor. Optional `spec_documents` takes the datasheet paths the spec agent checked for each vendor (its `product_paths`): the agent checks that the model number each bid names appears in those datasheets, and flags it for a person if not (for any bid that could win, and for any bid left out for failing), because then the spec result may be about a different product. Vendor IDs must match between the two agents, or the agent flags it. Taxes are never estimated (the rate depends on the project), so when a bid that includes tax loses to one that doesn't, the agent flags it and says how small the tax would have to be for the leader to stay cheaper. A full example is in `data/bids/case_01/input.json`; `data/bids/case_05/input.json` also passes the datasheets. To score it against its answer key: `python -m agents.bid_leveler.eval data/bids/case_01`.

How the bid leveler prices an item a bid leaves out (freight, startup, spare parts, ...):
1. The vendor's own price for it, if the bid gives one (an option or adder), checked against the quote.
2. Otherwise, what other vendors quoted for the same item, labeled with who quoted it.
3. Only if no bid prices it, a rule-of-thumb share of the base price (`allowance_rates`). These rates are our assumption, not sourced yet, so every amount from steps 2 and 3 is labeled an estimate.

The agent recommends on its own only if the winner stays the winner with every estimate at zero and at double. Otherwise a person decides: the output says how cheap the missing items would have to be for another bid to win, and drafts emails asking each vendor to price what it left out.

To see the evidence highlighted in the source documents (works for any agent):

```bash
python -m agents.bid_leveler.agent data/bids/case_02/input.json > output.json
python -m shared.highlight output.json data/bids/case_02/input.json
```

This writes PDFs to `highlights/` with every verified quote highlighted: green = complies, red = deviates, yellow = missing or unclear. Hover over a highlight to see its finding.

For the bid leveler, one page with the decision, a price chart, what each bid includes (hover for the bid's own words), the vendor emails and the highlighted PDFs:

```bash
python -m agents.bid_leveler.report output.json data/bids/case_02/input.json
```

Open `highlights/report.html` in a browser.

```json
{"schedule_path": "data/schedule/schedule.csv", "orders_path": "data/schedule/orders.csv"}
```

Delivery risk CSV columns:
- `schedule.csv`: `item_id,need_by_date`
- `orders.csv`: `po_id,item_id,vendor_id,order_date,lead_time_weeks_min,lead_time_weeks_max`, plus optional `received_date` and `status` (`cancelled` rows are ignored)

Risk: high if the earliest arrival is after the need-by date, medium if only the latest arrival is, or if the latest arrival is within `buffer_days` (default 14) of it, otherwise low. An open order that is past its arrival window or its need-by date, and not received, is high.

The delivery risk agent can also check bids for an item that isn't ordered yet, using the bid leveler's output (`orders_path` is then optional):

```json
{"schedule_path": "data/schedule/schedule.csv", "item_id": "SWGR-480V-01", "order_date": "2026-12-07",
 "bids": [{"vendor_id": "V-B", "path": "data/bids/case_05/vendor_b.txt",
           "lead_time_weeks_min": 30, "lead_time_weeks_max": 32,
           "lead_time_quote": "Lead time: 30 to 32 weeks after approved drawings.",
           "leveled_price": 201731.25, "spec_verdict": "passes"}]}
```

`lead_time_weeks_min`, `lead_time_weeks_max`, `leveled_price` and `spec_verdict` are in the bid leveler's `result.bids`; `lead_time_quote` is the quote of its `<vendor>/lead_time` finding; `path` is the bid file given to the leveler. For each bid the agent says when it would arrive if ordered on `order_date` (default today) and checks the quote is in the bid. Then it checks the bid the leveler ranks first (`recommended_vendor_id`, or else the cheapest bid that doesn't fail spec): if that bid may be late while another one would arrive in time, a person decides between schedule and price. When a bid counts its lead time from drawing approval, the agent can't know how long approval will take, so it says how many weeks of approval the schedule has room for.

## Call the agents from Amber (MCP server)

```bash
python mcp_server.py                              # stdio, for Amber / Claude Desktop / MCP Inspector
python mcp_server.py --transport streamable-http  # HTTP
```

Tools: `check_spec_compliance`, `level_bids`, `check_delivery_risk`, `discover_alternatives`, `draft_clarifications`, `predict_lead_time`, `simulate_schedule_impact`, `audit_post_award`, `score_vendors`, and `run_procurement_chain` (all of them in order, each output feeding the next). Every tool returns the shared JSON format.

## Lead time predictor and schedule simulator accuracy

- Lead time predictor, `python -m agents.lead_time.eval`: on 19 published figures held out from its market table, 15 (79%) fall inside its P10-P90 and 15 (79%) overlap it; honest ranges would hold about 80%. Before 8 Dec it held 11 (58%): its ranges were too narrow. `python -m agents.lead_time.calibrate` sets how wide they are using only the market table (leave one source out, smallest spread that holds 80%), so the held-out figures played no part in it. Published sources disagree widely, so ranges are wide (median 101 weeks) and a market-only range always goes to a person. How the table was built and checked: `data/lead_times/README.md`.
- Schedule impact simulator, `python -m agents.schedule_impact.eval`: 35/35 checks on two schedules whose answers were worked out by hand by someone who hadn't read the agent's code (`data/schedule/holdout_case_*`).

Both use no AI model: cost $0, under a second per run (the simulator takes about 1.5 s at 5,000 runs).

## Bid leveler accuracy

Scored with `python -m agents.bid_leveler.eval data/bids/case_0*` against hand-written answer keys (fields, scope items, model numbers, prices bids give for excluded items, risky terms, revision changes, recommendation, handoff to a person, and whether each quote is really in the bid).

| Case | What it tests | Gemini 2.5 Flash (current version) | Groq gpt-oss-120b (earlier version) |
| --- | --- | --- | --- |
| 1 | Hidden exclusions, short validity, a revision that cuts price but drops startup | 44/44 facts, 41/41 quotes | 44/44 facts, 45/45 quotes |
| 2 | Real PDFs with tables and fine print, trade jargon, a decoy total, options that price other things, a budgetary estimate | 42/42, 32/32 (also flagged 2 terms as risky that the key doesn't) | 41/42, 32/32: right facts, but no recommendation (a currency gap, fixed since) |
| 3 | A revision letter that only changes some terms (and prices startup as an adder), contradictions between pages | 43/43, 41/41 | 40/43, 42/42: **wrong winner** (misread V-H's startup as excluded) |
| 4 | Different equipment (UPS), a failed spec check, a hidden instruction aimed at AI, a near tie | 39/40, 34/34: one risky term missed | 38/40, 33/33: right decision, two terms misread |
| 5 | Bids for the same products as the spec agent's test datasheets: a vendor that fails spec, one that needs review, tax included in one bid but not another, model numbers checked against the datasheets | 43/43, 35/35 | not run |
| 6 (blind) | A 1000 kW generator, written by an independent assistant that had not seen the agent: a cheapest bid that isn't cheapest once its own adders are counted, Ex Works fine print, a total line that disagrees with the itemized prices, a 10-day validity, escalation, a decoy option | 43/44, 37/37: took V-P's stated total ($427,900) instead of its itemized prices ($437,900), which its terms say govern; the right pick (V-N) and handoff anyway | not run |

- Gemini 2.5 Flash (the default model): one run per case, cases 1-5 on 2026-12-05 and case 6 on 2026-12-08, with every fix in this README. Runs saved before 8 Dec show `cost_usd` 0 because 2.5 Flash had no price in our table then; it now uses the last published price (see Model and cost).
- Groq: measured before the model-number and tax checks were added. It is noticeably less reliable than Gemini on these cases: one wrong winner in four. Use it only when Gemini's daily limit is used up, and check its decisions.
- Answers vary between runs of the same model. One Groq run of case 2 picked the wrong winner because PDF tables lost their columns; tables are now read row by row, and later runs got case 2's scope right. Report the worst of several runs, not the best.
- Every quote in every output was found in its bid. The check ignores case and spacing and allows tiny wording differences (90% the same); a quote that carries a number must match exactly, and the number must be in it. A quote that drops or adds a "not" doesn't count either: one copied from just after a negation ("Included: offloading" from "Not included: offloading") or cut from inside a word ("compliant" from "non-compliant") is rejected. A quote that isn't found is never passed off as true: the finding is flagged for a person.
- In all five cases the top bids are closer together than the cost of the items they don't price, so the agent hands the decision to a person and drafts the vendor emails. The answer keys expect that.
- A run costs about $0.01–0.04 at paid-tier prices ($0 on the free tiers).
- We wrote cases 1 to 5 while building the agent (case 5 after the model-number and tax checks), so treat them as a practice score. Case 6 is the honest test: written by someone who hadn't seen the agent's instructions, run once on 8 Dec 2026 (Gemini 2.5 Flash, 19.8 s, $0.0092 at paid-tier prices), with no changes to the agent before or after.

## Repo layout

```
shared/
  schemas.py     shared JSON format (Evidence, Finding, AgentOutput) + build_output()
  llm.py         ask(): one Gemini (or Groq) call returning a validated object, with cost and time
  documents.py   load(): reads PDF, CSV and text files as numbered pages
  proof.py       verify(): checks every quote exists in its document, flags the rest for a person
  highlight.py   makes PDF copies of cited documents with each verified quote highlighted
agents/            one folder per agent: agent.py, tests/, and eval.py where it has an accuracy score
  spec_compliance/  bid_leveler/  lead_time/  delivery_risk/  schedule_impact/
  clarification_drafter/  product_discovery/
mcp_server.py      the MCP server: one tool per agent, plus run_procurement_chain
scripts/
  amber_demo.py    the demo dashboard (amber_demo.html), calling the agents through the MCP server
data/              spec, datasheets, bids, schedule, market lead times, answer keys, saved demo runs
```

## How every agent works

1. Load documents with `shared.documents.load`.
2. Ask the model with `shared.llm.ask(system, prompt, ReplyModel)`, where `ReplyModel` is a Pydantic model.
3. Run `shared.proof.verify` on the findings. It marks each quote `verified`, and sets `needs_human` when a quote can't be found or confidence is under 0.7.
4. Return `shared.schemas.build_output(...)`, which adds the run ID, overall confidence, model, cost and time.

## Rules for every agent

- Every finding has at least one evidence quote with its `doc_id` and page.
- Never invent vendors, products, model numbers, prices or sources. If unsure, use `unclear` or `missing` with low confidence.
- `status` is one of `complies`, `deviates`, `missing`, `unclear`. Dates are `YYYY-MM-DD`.
- Test on documents you did not use while building the agent.

## Data

Only public documents or files we wrote ourselves; no confidential client data.

- `data/bids/case_01/` to `case_04/`: written by us (synthetic bids from fictional companies, each with an answer key in `expected.json` that lists its traps).
- `data/bids/case_05/`: written by us. Synthetic bids for the same fictional products as the synthetic datasheets `data/datasheets/vendor_a.pdf` to `vendor_c.pdf` (written by Kasak for the spec compliance agent), so the two agents can be tested together on matching documents. Its `spec_verdicts` are what the spec compliance agent returned for those datasheets.

- `data/bids/case_06/`: a blind test case (a 1000 kW generator, three fictional bidders) and its answer key, written by an independent AI assistant that had not seen the bid leveler's code, prompts or outputs. Its traps are listed in its README.
- `data/spec/spec.pdf` and `data/datasheets/vendor_a.pdf` to `vendor_c.pdf`: written by us (synthetic, modeled on CSI MasterFormat Section 26 23 00), generated by `agents/spec_compliance/tests/generate_sample_pdfs.py`.
- `data/datasheets/real/`: public manufacturer documents (Siemens Type WL, ABB ReliaGear LV SG), with links in `SOURCES.md`. Product discovery searches these.
- `data/delivery_eval/case_01/`: a blind delivery risk case (fictional items and orders) with a hand-worked answer key, by the same independent assistant; score it with `python data/delivery_eval/score.py data/delivery_eval/case_01`.
- `data/post_award_eval/case_01/`, `data/vendor_scorecard_eval/case_01/`: blind cases for agents 8 and 9 (fictional suppliers) with answer keys, by independent assistants that had not seen the code; run each folder's `score.py`.
- `data/post_award/`: synthetic post-award documents (a clean set and a set with planted problems) for fictional Vendor C after it wins bid case 5. See its README.
- `data/vendor_history/past_orders.csv`: **simulated** past orders for the fictional bidders, to demonstrate the scorecard. Not real vendor records.
- `data/drafter_eval/case_01/`: a blind clarification drafter case (fictional transformer bids) and its answer key, by an independent assistant that had not seen the drafter's code; `python data/drafter_eval/case_01/score.py`.
- `data/spec/eval/cases.json`: answer keys for the spec compliance agent on all five datasheets above, labeled from the documents by the same independent assistant. See its README.
- `data/demo/`: real outputs of our agents saved for the demo page (not edited), and the demo's purchase orders. See its README.
- `data/lead_times/market.csv` and `holdout.csv`: public web pages, one row per figure with its link, date and exact sentence; see `data/lead_times/README.md`.
- `data/schedule/activities.csv`, `orders.csv`, `schedule.csv` and `holdout_case_*`: written by us (a sample data-center schedule and orders).

## Model and cost

Every output reports its `model`, `time_seconds`, `cost_usd`, and `tokens_in` and `tokens_out` (prompt and reply tokens over all its model calls; reply tokens include the model's thinking tokens, which are billed as output). The demo's **Usage** button shows them for each agent and for the whole system. `cost_usd` is what the run would cost at the model's paid-tier price; we ran on the free tier and paid $0. Measured on our own runs:

| Agent | AI model | Time per run (measured) | Cost per run at paid-tier prices |
| --- | --- | --- | --- |
| Spec compliance | Gemini 2.5 Flash | 13-60 s per 2-page datasheet; 45 s for the 6-page ABB bulletin and 186 s for the 46-page Siemens catalog (8 Dec) | at least $0.014-0.015 per datasheet up to 6 pages and $0.028 for the 46-page catalog (8 Dec). These left out the model's thinking tokens, which are billed as output; fixed on 8 Dec, so the real cost was higher |
| Bid leveler | Gemini 2.5 Flash | 5-27 s per bid package (cases 1, 5 and 6, 5-8 Dec) | about $0.009 (case 5 on its own: $0.0087; case 6: $0.0092) |
| Product discovery | Gemini 2.5 Flash, through the spec checker once per shortlisted product | 97 s for case 5 with 2 shortlisted products (6 Dec) | about one spec check per product; not measured at a price |
| Lead-time predictor | none | about 0.02 s per call, plus about 1 s to load on first use | $0 |
| Delivery risk | none | under 0.1 s | $0 |
| Schedule impact | none | about 0.2 s at 500 simulations, 1.5 s at 5,000 | $0 |
| Clarification drafter | none | under 1 s | $0 |
| Post-award auditor | none | under 0.1 s | $0 |
| Vendor trust scorecard | none | under 0.1 s | $0 |
| Full chain (`run_procurement_chain`) | as above | about the sum of the agents it calls; the spec checks dominate | about the sum of the AI agents |

Times depend on the model provider's response time, so treat them as rough.

**Model.** The default is `gemini-2.5-flash` (set `KAYA_MODEL` in `.env`), because every result in this README was measured with it. Google no longer lists its price, so `shared/llm.py` uses the last published one ($0.30 per million input tokens, $2.50 per million output tokens), with a link to the archived price page. The Gemini free tier allows about 20 requests per day per key for each model. Other options: `gemini-4-hydrogen` (stronger, $1.50 / $7.50, not yet measured on this version) or `gemini-3.8-flash` ($0.75 / $3.75), each with its own daily limit; Groq's free tier with `KAYA_MODEL=groq/openai/gpt-oss-120b` and `GROQ_API_KEY` (1,000 requests a day, less accurate on our bid cases; see Bid leveler accuracy); or an open-weight model on your own server (see Private deployment).

## Private deployment

Some customers can't send drawings, specs or bids to a cloud AI service. There are two parts to this:

- **The six agents without AI** (lead time, delivery risk, schedule impact, clarification drafter, post-award auditor, vendor scorecard) never call a model. They only read local files, so no data leaves the machine they run on.
- **The three AI agents** (spec compliance, bid leveler, product discovery) can use an open-weight model on a server the customer controls instead of Gemini. Run [Ollama](https://ollama.com) on that server, then set:

  ```
  KAYA_MODEL=ollama/<model>        # e.g. ollama/llama3:latest
  OLLAMA_HOST=http://<server>:11434
  ```

  Every prompt and document then goes only to that server, and no API key is needed. The reply must match the same JSON schema as with Gemini, so the outputs, quotes and confidence checks work the same way. Runs report `cost_usd` 0, because there is no per-token charge; the server's own cost is not counted.

What we checked: the code sends requests to `OLLAMA_HOST` and reads the replies correctly, tested against a stand-in server on 8 Dec. What we haven't checked: accuracy and speed with any open-weight model. Our 8 GB laptops are too small to run one alongside the rest, so every accuracy number in this README is for Gemini 2.5 Flash only. Measure a model on the eval cases before using it for real decisions.

## For the team

Who owns what:

| Agent | Owner | Folder | Uses an AI model? |
| --- | --- | --- | --- |
| Spec Compliance Checker | Kasak | `agents/spec_compliance/` | Yes |
| Bid Leveler | Aditya | `agents/bid_leveler/` | Yes |
| Delivery Risk Checker | Aditi | `agents/delivery_risk/` | No (date math for now) |
| Product Discovery: finds alternative products in the local datasheet catalog | Kasak | `agents/product_discovery/` | No, but it runs the spec compliance agent on each candidate |
| Clarification Drafter: vendor questions from the other agents' gaps | Kasak | `agents/clarification_drafter/` | No |
| Lead Time Predictor: realistic lead-time range (P10/P50/P90) and what drives it | Aditya, Kasak | `agents/lead_time/` | No |
| Schedule Impact Simulator: what late deliveries do to the milestones (critical path + Monte Carlo) | Aditya | `agents/schedule_impact/` | No |

Work only in your own folder. Changes to `shared/` affect everyone, so tell the team first.


Git workflow:

- Make a branch for your agent: `git checkout -b kasak/spec-compliance` (or `aditya/bid-leveler`, `aditi/delivery-risk`).
- Commit often; open a pull request into `main` when your agent runs.
- Pull `main` before starting work each session: `git pull origin main`.
