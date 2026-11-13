# Available runtimes

Copy this file into the run directory and **delete the lines for anything you don't have**.
Use only what is listed. Unlisted runtimes are simply not used: mention that once where it matters;
never invent a result for them.

Work only inside the run directory, except for the runtimes listed here. Credentials are in
the environment; never print or write them.

- **Python (always):** `python3.12` with pandas, networkx, scikit-learn and SciPy (HiGHS). Use them as
  CPU analogs of cuDF, cuGraph, cuML and cuOpt, written so each script runs unchanged on GPU. Save
  LP/MILP arrays (objective, constraints, bounds, integrality) in `outputs/` for cuOpt. Every output
  records the backend that actually ran, labeled as a CPU control, e.g.
  `"backend": "pandas 2.3, CPU control for cuDF"`. Never claim a GPU library ran when it did not.
- **NVIDIA models** (`$NVIDIA_INFERENCE_ENDPOINT`, `$NVIDIA_INFERENCE_API_KEY`; IDs in `models.json`):
  - Embed (plain HTTP): `POST /embeddings`; prefix texts with `query: ` or `passage: ` (the hosted model ignores `input_type`).
  - Rerank (plain HTTP): `POST /rerank` with `{"model", "query", "documents": [str]}`. Use it when there is something to rank.
- **Kumo (optional, hosted):** `$KUMO_PYTHON` has `kumo-relational-client`. Use
  `HostedKumoRouteAdapter(os.environ['NV_DEV_KEY'])` from `$REPO/scripts/run_kumo_relbench.py` and
  `RelationalClient(url=adapter.url)`. See the `kumo-prediction` skill.
- **Auto-Ontology (optional):** `$AUTO_ONTOLOGY_DIR` has a compiled catalog of this scenario
  (`supply_mvp`). Run a script there with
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
