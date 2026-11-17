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
- **NVIDIA models** (`$NVIDIA_API_KEY`, a build.nvidia.com key; model IDs and endpoints in `models.json`). Call
  them directly over HTTP with `Authorization: Bearer $NVIDIA_API_KEY`:
  - Parse (for document images, e.g. `data/docs/scans/`): `POST https://integrate.api.nvidia.com/v1/chat/completions`
    with model `nvidia/nemotron-parse`, one user message holding the page as
    `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`, and
    `"tools": [{"type": "function", "function": {"name": "markdown_bbox"}}]`; the text comes back in the tool call's
    arguments (JSON: a list of pages, each a list of elements with `bbox`, `type` and `text`).
  - Embed: `POST https://integrate.api.nvidia.com/v1/embeddings` with
    `{"model": "nvidia/nemotron-3.5-embed-1b", "input": [str], "input_type": "query" | "passage"}`.
  - Rerank: `POST https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking` with
    `{"model": "nvidia/nemotron-3.5-rerank-8b", "query": {"text": str}, "passages": [{"text": str}]}`; it returns
    `rankings` as `{"index", "logit"}`, best first. Use it when there is something to rank.
- **Kumo (optional, hosted):** `nvidia/kumo-relational` on build.nvidia.com with the same `$NVIDIA_API_KEY`, through
  `kumo-relational-client[relational]` (installed for `python3.12`). Follow the `kumo-prediction` skill, which bundles
  the route adapter the client needs.
- **Auto Ontology (optional):** a deployment at `$AUTO_ONTOLOGY_API_URL` (token in `$AUTO_ONTOLOGY_API_TOKEN`) that
  has ingested `data/warehouse.sqlite` as database `warehouse`. Ask it as the `nvidia-ontology-query` skill describes
  (MCP, or the REST gateway); a question takes tens of seconds to minutes. If one has not answered after 10 minutes,
  stop waiting on it and record it as unanswered. Check its SQL and rows before relying on an answer.
- **Skills:** in `.agents/skills/`, where your harness finds them: cuDF, cuML, cuOpt and Auto Ontology skills from
  those libraries' repositories, and `kumo-prediction` and `cugraph-graph-analysis` from this example's repository.
