# Lead-Time Data Sources

All numbers used by `agents/lead_time/agent.py` are read at runtime from CSV files in this folder (no hardcoded lead times in code):

- `market.csv`: Market lead-time ranges by equipment category. Every row includes `published`, `publisher`, `cites`, `url`, and an exact `quote` verified at load time. Entries labeled `Simulated` were written by our team and modeled on typical North American commercial/data-center electrical lead times.
- `stages.csv`: Stage-driver proportions (`drawing_approval`, `fabrication`, `factory_test`, `transit`) labeled `simulated`, read at runtime to decompose any predicted lead-time range into actionable schedule drivers.
