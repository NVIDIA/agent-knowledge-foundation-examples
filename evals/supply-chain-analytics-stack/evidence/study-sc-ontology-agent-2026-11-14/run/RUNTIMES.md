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
- **Auto Ontology (optional):** a deployment at `$AUTO_ONTOLOGY_API_URL` (token in `$AUTO_ONTOLOGY_API_TOKEN`) that
  has ingested `data/warehouse.sqlite` as database `warehouse`. Ask it as the `nvidia-ontology-query` skill describes
  (MCP, or the REST gateway); a question takes tens of seconds to minutes. Check its SQL and rows before relying on an
  answer.
- **Skills:** in `.agents/skills/`, where your harness finds them: cuDF, cuML, cuOpt and Auto Ontology skills from
  those libraries' repositories, and `kumo-prediction` and `cugraph-graph-analysis` from this example's repository.
