# Lead-time data: how it was built

`agents/lead_time/agent.py` reads every lead-time figure at run time from `market.csv`; there are no
lead-time numbers in the code. Each row is one figure from one public web page.

## Columns

`row_id, category, subtype, weeks_low, weeks_high, figure_kind, period, published, publisher, cites,
title, url, quote, region, checked_on`

- `quote`: the exact words on the page that state the figure.
- `url`: the public page. The agent refuses a row without an http(s) link.
- `cites`: the original data source when a page repeats someone else's numbers. Pages citing the same
  source count as one source.
- Weeks are converted from the page's own unit (months x 4.345, years x 52.18). `figure_kind` records
  whether the page gave a range, "up to", "at least" or one typical figure.

## How it was collected (6 December 2026)

1. Pages published from 2023 onwards were found by web search: manufacturers, industry bodies,
   construction and real-estate firms, and trade press.
2. Every quote was checked word for word against the page itself, fetched with curl and turned into
   plain text (`scripts/check_lead_time_sources.py`). Search snippets and page summaries were never used
   as quotes. 86 figures were collected; 75 remained after removing duplicates, and all 75 were found
   on their pages.
3. Before anyone looked at the numbers, a fixed rule (`scripts/split_lead_time_holdout.py`) grouped the
   figures by original source and set aside 30% of the sources in each category with at least 3
   sources: 56 figures went into `market.csv` and 19 into `holdout.csv`.

Anyone can re-check every quote against the live pages:

    python scripts/check_lead_time_sources.py --csv data/lead_times/market.csv

## Coverage and gaps

`market.csv` (56 figures):

| Category | Sources | Figures |
|---|---|---|
| generator | 8 | 8 |
| transformer_power | 5 | 10 |
| chiller | 5 | 8 |
| ups | 4 | 6 |
| switchgear_mv | 3 | 5 |
| transformer_distribution | 3 | 4 |
| switchgear_lv | 2 | 2 |
| switchboard | 2 | 3 |
| crah_crac | 2 | 3 |
| cooling_tower | 2 | 2 |
| switchgear_unspecified | 2 | 2 |
| transformer_unspecified | 2 | 2 |
| ats | 1 | 1 |

There are no figures for panelboards, PDUs or busway. For those, the agent says it has no data and
asks for a vendor quote.

## Accuracy on the held-out figures

Run `python -m agents.lead_time.eval` (prediction date 2026-12-06):

| | Held-out figure inside P10-P90 | Ranges overlap | Median P10-P90 width |
|---|---|---|---|
| Predictor (by equipment type), calibrated 8 Dec | 15/19 (79%) | 15/19 (79%) | 101 weeks |
| Predictor before calibration | 11/19 (58%) | 14/19 (74%) | 57 weeks |
| Baseline (all types pooled) | 18/19 (95%) | 18/19 (95%) | 130 weeks |

Honest ranges would hold about 80% of the held-out figures; this predictor now holds 79%. Its ranges used to be
too narrow (58%). `python -m agents.lead_time.calibrate` sets how far a new source may sit from the ones in the
table, using only `market.csv` (leave one source out, the smallest spread that holds 80%); the held-out figures
played no part in it. Published sources
disagree widely: one held-out transformer figure is about five times another. So a range from market
figures alone is uncertain, and the agent always sends it to a person with "get a quote". The pooled
baseline holds more figures only because its range is more than twice as wide.

`stages.csv` (a split of the lead time into approval, fabrication, test and transit) was removed: its
shares were made up, not sourced. The stage breakdown is empty unless a sourced stages file is given.
