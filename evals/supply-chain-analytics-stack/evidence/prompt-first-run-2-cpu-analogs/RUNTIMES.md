# Available runtimes (this machine)

Work only inside this directory. Do not read other paths except the runtimes and the one adapter module listed here. Credentials are already in the environment (`NV_DEV_KEY`, `NVIDIA_INFERENCE_ENDPOINT`, `NVIDIA_INFERENCE_API_KEY`); never print or write them.

- **No local NVIDIA GPU yet; a remote GPU machine will rerun these scripts.** Use the CPU analogs below and write each analytic script so it runs unchanged on the GPU:
  - **pandas** for tabular work (cuDF analog): the same script runs on GPU as `python -m cudf.pandas script.py`.
  - **networkx** for graph work (cuGraph analog): the same calls dispatch to GPU through the nx-cugraph backend.
  - **scikit-learn** for explicit-feature models (cuML analog): the same script runs on GPU as `python -m cuml.accel script.py`.
  - **SciPy HiGHS** (`scipy.optimize.milp` / `linprog`) for allocation (cuOpt analog): build the LP/MILP as explicit arrays (objective, constraint matrix, bounds, integrality) and save them to `outputs/`, so the same formulation can be handed to cuOpt.
  Record the backend actually used in each output (e.g., `"backend": "pandas (CPU analog of cuDF)"`). Do not claim a GPU library ran.
- **General Python:** `python3.12` has pandas, networkx, scikit-learn and SciPy (HiGHS).
- **Kumo relational prediction (hosted, CPU client):** `/Users/cafzal/Documents/nvidia-libraries/.envs/kumo-latest/bin/python` has `kumo-relational-client==1.0.2` (also pandas). The hosted API Catalog route needs the loopback adapter `HostedKumoRouteAdapter(api_key)` from `/Users/cafzal/Documents/analytics-mvp-worktree/scripts/run_kumo_relbench.py` (add `/Users/cafzal/Documents/analytics-mvp-worktree` and its `scripts/` to `sys.path`). Use `RelationalClient(url=adapter.url)` and `client.relational(graph).predict_task(context=..., predict=..., task_type=..., entity_table=...)`. See `skills/` for Kumo guidance.
- **NeMo Retriever (hosted parse/rerank, CPU client):** `/Users/cafzal/Documents/nvidia-libraries/auto-ontology/.venv/bin/python` has `nemo-retriever==26.8.1`. Rerank: `nemo_retriever.operators.rerank.rerank_hits(query, hits, rerank_invoke_url='https://ai.api.nvidia.com/v1/retrieval/nvidia/llama-nemotron-rerank-vl-1b-v2/reranking', model_name='nvidia/llama-nemotron-rerank-vl-1b-v2', api_key=os.environ['NV_DEV_KEY'])`.
- **Ontology:** treat `scenario.json` definitions as the approved source.
- **Skills:** verified snapshots in `skills/` (see `skills/INDEX.md`).
