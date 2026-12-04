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

Give the code access to Claude, using one of these:

- **Sign in (no key needed):** install the `ant` tool (macOS: `brew install anthropics/tap/ant`), then run `ant auth login`.
- **API key:** create one at https://platform.claude.com/settings/keys and put it in `.env` as `ANTHROPIC_API_KEY=...`. Never commit `.env`.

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
- `orders.csv`: `po_id,item_id,vendor_id,order_date,lead_time_weeks_min,lead_time_weeks_max`

## Repo layout

```
shared/
  schemas.py     shared JSON format (Evidence, Finding, AgentOutput) + build_output()
  llm.py         ask(): one Claude call returning a validated object, with cost and time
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

Default model: `claude-opus-5-5` ($4 input / $20 output per million tokens), set in `.env` as `KAYA_MODEL`. Every output reports `model`, `cost_usd` and `time_seconds`.

## Git workflow

- Make a branch for your agent: `git checkout -b kasak/spec-compliance` (or `aditya/bid-leveler`, `aditi/delivery-risk`).
- Commit often; open a pull request into `main` when your agent runs.
- Pull `main` before starting work each session: `git pull origin main`.
