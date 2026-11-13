# Available runtimes

Copy this file into the run directory and **delete the lines for anything you don't have**.
(Operators: to switch a runtime off for a comparison, also remove its key, path or host from the agent's
environment; a deleted line alone leaves it callable.)
Use only what is listed. Unlisted runtimes are simply not used: mention that once where it matters;
never invent a result for them.

Work only inside the run directory, except for the runtimes listed here. Credentials are in
the environment; never print or write them.

- **Python (always):** `python3.12` with pandas, networkx, scikit-learn and SciPy (HiGHS). Use them as
  CPU analogs of cuDF, cuGraph, cuML and cuOpt, written so each script runs unchanged on GPU. Save
  LP/MILP arrays (objective, constraints, bounds, integrality) in `outputs/` for cuOpt. Every output
  records the backend that actually ran, labeled as a CPU control, e.g.
  `"backend": "pandas 2.3, CPU control for cuDF"`. Never claim a GPU library ran when it did not.
- **GPU (optional):** `$GPU_PYTHON` (with `$GPU_HOST` for SSH): rerun the scripts there with
  `python -m cudf.pandas script.py`, `python -m cuml.accel script.py`, the nx-cugraph backend, and
  cuOpt on the saved LP/MILP arrays. Report CPU and GPU timings per stage.
- **NVIDIA models** (`$NVIDIA_INFERENCE_ENDPOINT`, `$NVIDIA_INFERENCE_API_KEY`; IDs in `models.json`):
  - Parse (needs `$RETRIEVER_PYTHON` and document images, e.g. `documents/` or `data/docs/scans/`): NeMo Retriever SDK:
    `nemotron_parse_pages(df, invoke_url=<endpoint>/chat/completions, api_key=..., nemotron_parse_model=<parse model>, extract_text=True)`,
    where `df` rows are `{'page_image': {'image_b64': ...}, 'page_number': 1}`.
    The SDK sends the model's task prompt; a bare image-only chat call is unreliable.
  - Embed (plain HTTP): `POST /embeddings`. On inference-api, prefix texts with `query: ` or `passage: ` (it ignores
    `input_type` for this model); on build.nvidia.com send `input_type` instead.
  - Rerank (plain HTTP): `POST /rerank` with `{"model", "query", "documents": [str]}`. Use it when there is something to rank.
- **Kumo (optional, hosted):** `$KUMO_PYTHON` has `kumo-relational-client`. Use
  `HostedKumoRouteAdapter(os.environ['NV_DEV_KEY'])` from `$REPO/scripts/run_kumo_relbench.py` and
  `RelationalClient(url=adapter.url)`. See the `kumo-prediction` skill.
- **Auto-Ontology (optional):** `$AUTO_ONTOLOGY_DIR` has a compiled catalog of this scenario
  (`supply_mvp`; for enterprise data, `warehouse`: use that name below). Run a script there with
  `cd $AUTO_ONTOLOGY_DIR && set -a && . ./.env && set +a && .venv/bin/python /abs/path/script.py`.
  This is the complete API (no need to search the installation):
  ```python
  from auto_ontology.connectors import get_connectors
  from auto_ontology.retrieval.text_to_sql.main import stream_agent_response
  from auto_ontology.retrieval.text_to_sql.state import TextToSQLPayload
  from auto_ontology.utils import get_data_objects_retriever, get_semantic_objects_retriever
  conn = {c.database_name: c for c in get_connectors()}['supply_mvp']
  payload = TextToSQLPayload(question='...', calculation_only=True, connectors=[conn], path_state={},
      custom_prompts='', acronyms=[], data_retriever=get_data_objects_retriever(),
      semantic_retriever=get_semantic_objects_retriever())
  for event in stream_agent_response(payload):  # dicts; read type 'sql' (event['sql']) and 'result' (event['answer'])
      ...
  ```
  Each query takes about a minute. Answers are proposals to check against `scenario.json`.
- **Skills:** verified snapshots in `skills/`; `skills/loaded-skills.json` maps each `guidance-N.md` to its skill.
