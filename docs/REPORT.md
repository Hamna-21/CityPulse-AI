# CityPulse AI — Project Report Draft

## Abstract

CityPulse AI is an explainable delivery-control-tower digital twin for a CMS-seeded smart city. It combines OEL route planning, adversarial search, constraint satisfaction, Bayesian delay risk, disruption-aware simulation and a validated natural-language tool interface. The implementation preserves the generated city and writes reproducible evidence under `results/`.

## Formal model

The agent's performance measures are on-time delivery rate, route cost, interceptions, failed deliveries, replanning and rescheduling. The environment contains terrain, obstacles, stops, vehicles, rivals, time windows and dynamic incidents. Movement is performed through the OEL transition rules. The system is sequential, stochastic, dynamic, partially observable and multi-agent.

## Architecture and algorithms

`src/core/instance.py` loads the same CMS-driven OEL city. `src/routing/engine.py` calls the existing A* implementation through the OEL `DeliveryProblem`, so obstacle and terrain behaviour is not duplicated. `src/adversarial/search.py` implements depth-limited Minimax and Alpha-Beta with node/pruning counters and a four-plus-feature evaluation. `src/scheduling/csp.py` models parcel vehicle-slot variables and uses MRV with forward checking. `src/risk/bayesian.py` counts simulator observations and provides exact conditional estimates plus manually implemented rejection sampling. `src/explainability/decisions.py` stores alternatives, constraints, score, risk and outcome.

## Experimental protocol

`run_all.py` fits risk observations with 5,000 samples, schedules the official parcel set, plans the complete multi-stop route with risk-adjusted costs, and runs matched C0/C1/C2 daily simulations for ten days. It writes the exact generated results; this document intentionally does not hard-code experimental numbers. Add the tables and figures generated from `results/official_results.json` after executing the run on the submission machine.

## Ethics and limitations

Synthetic risk data cannot establish real neighbourhood fairness. Risk-aware routing can repeatedly delay areas with fewer observations, and an LLM can select a wrong tool or invent an argument. Safeguards are evidence display, argument validation, human approval for high-impact actions, logging, manual override and subgroup monitoring. The API key is never stored in source code.

## Reproducibility

Install `requirements.txt`, run `python run_all.py`, then run `python -m pytest -v`. Launch `streamlit run app.py` for the control tower. The final submission should include the generated result JSON/CSV, charts, the full IEEE-formatted PDF, and a record of the live LLM test requests when credentials are available.
