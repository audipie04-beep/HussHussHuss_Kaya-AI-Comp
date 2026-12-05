# HussHussHuss: Kaya AI Grand Challenge (Track 03)

Procurement expert agents that Kaya's agent Amber can call. Each agent reads project documents, returns JSON in one shared format, cites the exact page and quote behind every answer, and hands uncertain answers to a person.

**Round 1 deadline:** Sunday 6 Dec 2026, 11:45pm IST.

## Who owns what

| Agent | Owner | Folder | Uses an AI model? |
| --- | --- | --- | --- |
| Spec Compliance Checker | Kasak | `agents/spec_compliance/` | Yes |
| Bid Leveler | Aditya | `agents/bid_leveler/` | Yes |
| Delivery Risk Checker | Aditi | `agents/delivery_risk/` | No (date math for now) |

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

For the bid leveler, `revision` and `allowance_rates` are optional. A full example is in `data/bids/case_01/input.json`. To score it against its answer key: `python -m agents.bid_leveler.eval data/bids/case_01`.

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

```json
{"schedule_path": "data/schedule/schedule.csv", "orders_path": "data/schedule/orders.csv"}
```

Delivery risk CSV columns:
- `schedule.csv`: `item_id,need_by_date`
- `orders.csv`: `po_id,item_id,vendor_id,order_date,lead_time_weeks_min,lead_time_weeks_max`

## Bid leveler accuracy

Scored with `python -m agents.bid_leveler.eval data/bids/case_0*` against hand-written answer keys (fields, scope items, prices bids give for excluded items, risky terms, revision changes, recommendation, handoff to a person, and whether each quote is really in the bid).

| Case | What it tests | Gemini Flash, current version | Gemini Flash, before pricing from bids |
| --- | --- | --- | --- |
| 1 | Hidden exclusions, short validity, a revision that cuts price but drops startup | 44/44 facts, 44/44 quotes, 50 s | 40/40, 44/44 |
| 2 | Real PDFs with tables and fine print, trade jargon, a decoy total, options that price other things, a budgetary estimate | not re-run yet (daily limit) | 39/39, 34/34 |
| 3 | A revision letter that only changes some terms (and prices startup as an adder), contradictions between pages | not re-run yet | 40/40, 46/46 |
| 4 | Different equipment (UPS), a failed spec check, a hidden instruction aimed at AI, a near tie | not re-run yet | 37/37, 37/37 |

- Every quote in every output was found word for word in its bid. A quote that isn't found is never passed off as true: the finding is flagged for a person.
- In all four cases the top bids are closer together than the cost of the items they don't price, so the agent hands the decision to a person and drafts the vendor emails. The answer keys expect that.
- Flash runs cost about $0.02–0.04 each at paid-tier prices ($0 on the free tier). Gemini Hydrogen also scored 100% on the earlier version but takes 3–4 minutes a case.
- We wrote these cases while building the agent, so treat this as a practice score. The honest test is a case written by someone who hasn't seen the agent's instructions.

## Repo layout

```
shared/
  schemas.py     shared JSON format (Evidence, Finding, AgentOutput) + build_output()
  llm.py         ask(): one Gemini call returning a validated object, with cost and time
  documents.py   load(): reads PDF, CSV and text files as numbered pages
  proof.py       verify(): checks every quote exists in its document, flags the rest for a person
  highlight.py   makes PDF copies of cited documents with each verified quote highlighted
agents/
  spec_compliance/agent.py
  bid_leveler/agent.py   bid_leveler/eval.py (scores it against answer keys)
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

## Model and cost

Default model: `gemini-4-hydrogen` on the Gemini free tier, set in `.env` as `KAYA_MODEL`. The free tier allows only **20 requests per day per key for each model** (Hydrogen and Flash each have their own 20; a full bid leveler test of all 4 cases uses about 14). Flash is about 8 times faster. To use it, set `KAYA_MODEL=gemini-3.8-flash` in `.env`, or run one command with `KAYA_MODEL=gemini-3.8-flash python -m ...`. Every output reports `model`, `time_seconds` and `cost_usd`. `cost_usd` is what the run would cost on the paid tier (Hydrogen: $1.50 input / $7.50 output per million tokens); on the free tier we pay $0.

## Git workflow

- Make a branch for your agent: `git checkout -b kasak/spec-compliance` (or `aditya/bid-leveler`, `aditi/delivery-risk`).
- Commit often; open a pull request into `main` when your agent runs.
- Pull `main` before starting work each session: `git pull origin main`.
