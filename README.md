# CityPulse AI

CityPulse AI is an instance-driven smart-city delivery control tower built on the group's original CS-370 OEL city. It reuses the supplied CMS-seeded generator and OEL route planner, then adds adversarial rival planning, fleet CSP scheduling, Bayesian delivery-risk estimation, explainability records, validated dispatcher tools, a digital-twin simulation loop and a Streamlit operations dashboard.

## Team stamp

Hamna Mushtaq (486820) | Sara Amin (462417) | Faiza Malik (475313) | Khansa Farooq (471827)

## Run

```powershell
python -m pip install -r requirements.txt
python run_all.py
python -m pytest -v
streamlit run app.py
```

`run_all.py` creates `results/official_results.json` and `results/metrics.csv`. The official city is generated from the member CMS IDs; the original OEL repository is not modified by this repository's runtime.

## Architecture

The `src/` package is separated into core models/instance loading, routing, adversarial search, scheduling, risk, simulation, dispatcher validation, explainability and analytics. `docs/TRACEABILITY.md` maps the assignment requirements to implementation files.

The live LLM dispatcher requires `GOOGLE_API_KEY` in `.env`. Without it, the dashboard exposes a clearly labelled validation/offline mode and does not claim that offline rules are LLM results.
