# Scripts (run from `scripts/`, in this order)

| Step | Command (CPU here) | GPU rerun (remote) | Output |
|---|---|---|---|
| Q1 inventory | `python3.12 q1_inventory.py` | `python -m cudf.pandas q1_inventory.py` | `outputs/q1_*.{json,csv}` |
| Q1 note rerank | `<auto-ontology venv>/bin/python q1_rerank_docs.py` | same (hosted) | `outputs/q1_rerank_receipt.json` |
| Q2 current plan | `python3.12 q2_current_plan.py` | `python -m cudf.pandas q2_current_plan.py` | `outputs/q2_current_plan.*` |
| Q3 exposure | `python3.12 q3_exposure.py` | `NX_CUGRAPH_AUTOCONFIG=True python q3_exposure.py` | `outputs/q3_exposure.*` |
| Q4 forecast | `python3.12 q4_forecast.py` | `python -m cuml.accel --profile q4_forecast.py` | `outputs/q4_forecast.json`, `q4_backtest.csv` |
| Q4 Kumo | `<kumo-latest venv>/bin/python q4_kumo_forecast.py` | same (hosted) | `outputs/q4_kumo_receipt.json` |
| Q4 allocation | `python3.12 q4_allocate.py` | hand `outputs/formulations/*.json` arrays to cuOpt | `outputs/q4_allocation.json` |
| Q5 scenarios | `python3.12 q5_scenarios.py` | as above | `outputs/q5_scenarios.*`, `answers/q5.json` |
| Q6 package | `python3.12 q6_manifest.py` | — | `answers/q6.json`, `outputs/q6_manifest.json` |

Shared modules: `common.py` (scenario loader/receipts), `coverage.py` (coverage evaluator, equal-share reference), `allocate.py` (lexicographic MILP + exhaustive verifier).
