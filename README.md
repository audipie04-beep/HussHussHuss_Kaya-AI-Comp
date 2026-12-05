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
          {"vendor_id": "V-B", "path": "data/bids/vendor_b.pdf"}],
 "spec_verdicts": {"V-A": "fails", "V-B": "passes"}}
```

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

Run the tests with `python -m pytest tests`.

## Repo layout

```
shared/
  schemas.py     shared JSON format (Evidence, Finding, AgentOutput) + build_output()
  llm.py         ask(): one Gemini call returning a validated object, with cost and time
  documents.py   load(): reads PDF, CSV and text files as numbered pages
  proof.py       verify(): checks every quote exists in its document, flags the rest for a person
agents/
  spec_compliance/agent.py
  bid_leveler/agent.py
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

## Model and cost

Default model: `gemini-4-hydrogen` on the Gemini free tier, set in `.env` as `KAYA_MODEL`. If you hit free-tier rate limits, switch to `gemini-3.8-flash` (also free). Every output reports `model`, `time_seconds` and `cost_usd`. `cost_usd` is what the run would cost on the paid tier (Hydrogen: $1.50 input / $7.50 output per million tokens); on the free tier we pay $0.

## Git workflow

- Make a branch for your agent: `git checkout -b kasak/spec-compliance` (or `aditya/bid-leveler`, `aditi/delivery-risk`).
- Commit often; open a pull request into `main` when your agent runs.
- Pull `main` before starting work each session: `git pull origin main`.
