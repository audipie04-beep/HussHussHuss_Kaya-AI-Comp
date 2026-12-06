# HussHussHuss: Kaya AI Grand Challenge (Track 03)

Procurement expert agents that Kaya's agent Amber can call. Each agent reads project documents, returns JSON in one shared format, cites the exact page and quote behind every answer, and hands uncertain answers to a person.

**Round 1 deadline:** Sunday 6 Dec 2026, 11:45pm IST.

## Who owns what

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

Tools: `check_spec_compliance`, `level_bids`, `check_delivery_risk`, `discover_alternatives`, `draft_clarifications`, `predict_lead_time`, `simulate_schedule_impact`, and `run_procurement_chain` (all of them in order, each output feeding the next). Every tool returns the shared JSON format.

## Lead time predictor and schedule simulator accuracy

- Lead time predictor, `python -m agents.lead_time.eval`: on 19 published figures held out from its market table, 11 (58%) fall inside its P10-P90 and 14 (74%) overlap it; honest ranges would hold about 80%. Published sources disagree widely, so a market-only range always goes to a person. How the table was built and checked: `data/lead_times/README.md`.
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

- Gemini 2.5 Flash: one run per case on 2026-12-05, with every fix in this README. It is not the team default (`gemini-4-hydrogen`), whose free-tier limit was used up that day; Hydrogen has not been measured on this version. Google no longer lists a price for 2.5 Flash, so its `cost_usd` shows 0.
- Groq: measured before the model-number and tax checks were added. It is noticeably less reliable than Gemini on these cases: one wrong winner in four. Use it only when Gemini's daily limit is used up, and check its decisions.
- Answers vary between runs of the same model. One Groq run of case 2 picked the wrong winner because PDF tables lost their columns; tables are now read row by row, and later runs got case 2's scope right. Report the worst of several runs, not the best.
- Every quote in every output was found in its bid. The check ignores case and spacing and allows tiny wording differences (90% the same); a quote that carries a number must match exactly, and the number must be in it. A quote that drops or adds a "not" doesn't count either: one copied from just after a negation ("Included: offloading" from "Not included: offloading") or cut from inside a word ("compliant" from "non-compliant") is rejected. A quote that isn't found is never passed off as true: the finding is flagged for a person.
- In all five cases the top bids are closer together than the cost of the items they don't price, so the agent hands the decision to a person and drafts the vendor emails. The answer keys expect that.
- A run costs about $0.01–0.04 at paid-tier prices ($0 on the free tiers).
- We wrote these cases while building the agent (case 5 after the model-number and tax checks), so treat this as a practice score. The honest test is a case written by someone who hasn't seen the agent's instructions.

## Repo layout

```
shared/
  schemas.py     shared JSON format (Evidence, Finding, AgentOutput) + build_output()
  llm.py         ask(): one Gemini (or Groq) call returning a validated object, with cost and time
  documents.py   load(): reads PDF, CSV and text files as numbered pages
  proof.py       verify(): checks every quote exists in its document, flags the rest for a person
  highlight.py   makes PDF copies of cited documents with each verified quote highlighted
agents/
  spec_compliance/agent.py
  bid_leveler/agent.py   bid_leveler/eval.py (scores it against answer keys)   bid_leveler/report.py (visual report)
  bid_leveler/demo.py    step-by-step walkthrough of one run, from input to output
  delivery_risk/agent.py
data/            spec, datasheets, bids, schedule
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

Only public documents or files we write ourselves; no confidential client data. Put files in `data/` and record where each one came from (link or "written by us") in this README before submitting.

- `data/bids/case_01/` to `case_04/`: written by us (synthetic bids from fictional companies, each with an answer key in `expected.json` that lists its traps).
- `data/bids/case_05/`: written by us. Synthetic bids for the same fictional products as the synthetic datasheets `data/datasheets/vendor_a.pdf` to `vendor_c.pdf` (written by Kasak for the spec compliance agent), so the two agents can be tested together on matching documents. Its `spec_verdicts` are what the spec compliance agent returned for those datasheets.

- `data/lead_times/market.csv` and `holdout.csv`: public web pages, one row per figure with its link, date and exact sentence; see `data/lead_times/README.md`.
- `data/schedule/activities.csv`, `orders.csv`, `schedule.csv` and `holdout_case_*`: written by us (a sample data-center schedule and orders).

## Model and cost

Cost and time per run, measured on our own runs (the `time_seconds` and `model` each output reports):

| Agent | AI model | Time per run (measured) | Cost per run |
| --- | --- | --- | --- |
| Spec Compliance Checker | Gemini 2.5 Flash | 13-28 s per datasheet (4 runs, 5-6 Dec) | $0 on the free tier |
| Bid Leveler | Gemini 2.5 Flash | 5-6 s per bid package (cases 1 and 5, 5 Dec) | $0 on the free tier |
| Product Discovery | Gemini 2.5 Flash (through the spec checker, once per shortlisted product) | 97 s for case 5 with 2 shortlisted products (6 Dec) | $0 on the free tier |
| Delivery Risk Checker | none | under 0.1 s | $0 |
| Clarification Drafter | none | 0.6 s | $0 |
| Lead Time Predictor | none | under 0.1 s for 5 items | $0 |
| Schedule Impact Simulator | none | about 1.5 s at 5,000 simulations | $0 |
| Full chain (`run_procurement_chain`) | as above | about the sum of the agents it calls; the spec checks dominate | $0 on the free tier |

Times depend on the model's response time, so treat them as rough. On the paid tier the AI agents would cost money: the outputs report `cost_usd` from the price table in `shared/llm.py`, but Google no longer lists a price for Gemini 2.5 Flash, so our measured runs show 0 and we have not measured a paid-tier cost.

Default model: `gemini-4-hydrogen` on the Gemini free tier, set in `.env` as `KAYA_MODEL`. The free tier allows only **20 requests per day per key for each model** (Hydrogen and Flash each have their own 20; a full bid leveler test of all 4 cases uses about 14). Flash is about 8 times faster. To use it, set `KAYA_MODEL=gemini-3.8-flash` in `.env`, or run one command with `KAYA_MODEL=gemini-3.8-flash python -m ...`. If both Gemini limits are used up, use Groq's free tier instead (1,000 requests a day): get a key at https://console.groq.com/keys, put it in `.env` as `GROQ_API_KEY=...`, and set `KAYA_MODEL=groq/openai/gpt-oss-120b`. It is less accurate than Gemini on our test cases (see Bid leveler accuracy), so check its decisions. A model missing from the price table in `shared/llm.py` (such as `gemini-2.5-flash`, which Google no longer lists) reports `cost_usd` 0 with a warning; that is not its real cost. Every output reports `model`, `time_seconds` and `cost_usd`. `cost_usd` is what the run would cost on the paid tier (Hydrogen: $1.50 input / $7.50 output per million tokens); on the free tier we pay $0.

## Git workflow

- Make a branch for your agent: `git checkout -b kasak/spec-compliance` (or `aditya/bid-leveler`, `aditi/delivery-risk`).
- Commit often; open a pull request into `main` when your agent runs.
- Pull `main` before starting work each session: `git pull origin main`.
