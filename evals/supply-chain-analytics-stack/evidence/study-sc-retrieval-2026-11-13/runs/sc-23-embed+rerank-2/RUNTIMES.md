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
- **NVIDIA models** (`$NVIDIA_INFERENCE_ENDPOINT`, `$NVIDIA_INFERENCE_API_KEY`; IDs in `models.json`):
  - Embed (plain HTTP): `POST /embeddings`. On inference-api, prefix texts with `query: ` or `passage: ` (it ignores
    `input_type` for this model); on build.nvidia.com send `input_type` instead.
  - Rerank (plain HTTP): `POST /rerank` with `{"model", "query", "documents": [str]}`. Use it when there is something to rank.
- **Skills:** verified snapshots in `skills/`; `skills/loaded-skills.json` maps each `guidance-N.md` to its skill.
