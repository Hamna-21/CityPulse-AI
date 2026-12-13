# Requirements traceability

| Specification requirement | CityPulse implementation |
|---|---|
| Same generated city | `src/core/instance.py` calls `make_instance` and `make_project_extension` |
| OEL route reuse | `src/routing/engine.py` calls `DeliveryProblem` and `a_star` |
| Minimax/Alpha-Beta | `src/adversarial/search.py` |
| CSP/MRV/forward checking | `src/scheduling/csp.py` |
| Bayesian risk and sampling | `src/risk/bayesian.py` |
| Four validated dispatcher tools | `src/dispatcher/tools.py` |
| Integrated daily simulation | `src/simulation/engine.py` and `run_all.py` |
| Explainable decisions | `src/explainability/decisions.py` |
| Dashboard | `app.py` |
| Automated tests | `tests/test_citypulse.py` |

The LLM adapter is intentionally disabled unless `GOOGLE_API_KEY` is supplied. Offline validation is clearly labelled and is not presented as an LLM experiment.
