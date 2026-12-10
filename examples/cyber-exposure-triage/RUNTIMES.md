# Available runtimes

This file lists the runtimes this run may use. `prepare_run.py --arms` writes it into the run directory without the
runtimes switched off; with your own harness, copy it and **delete the lines for anything you don't have**. Outside a
sandbox, also remove the key or host from the agent's environment; a deleted line alone leaves it callable.
Use only what is listed. Unlisted runtimes are simply not used: mention that once where it matters; never invent
a result for them. Without the retrieval line, search `data/documents/` yourself (grep or your own BM25) and still
cite document and chunk. Without the Auto Ontology line, answer the three ontology questions with your own SQL
over the schema and the SOP definitions and write `"ontology": "schema"` in `answers/run.json`. Without the GPU
line, the CPU controls are the result, labelled as such.

Work only inside the run directory, except for the runtimes listed here. Credentials are in
the environment; never print or write them.

- **Python (always):** `python3.12` with pandas, numpy, networkx and pyarrow (`utilities/requirements.txt`);
  SQL through the standard library's `sqlite3` over `data/db/estate.sqlite`. Use pandas and NetworkX as CPU
  analogs of cuDF and cuGraph, written so each script runs unchanged on GPU. Read telemetry one day partition
  at a time. Every output records the backend that actually ran, labelled as a CPU control, e.g.
  `"backend": "pandas 2.3, CPU control for cuDF"`. Never claim a GPU library ran when it did not.
- **GPU (optional):** rerun the scripts with `python -m cudf.pandas script.py` and the nx-cugraph backend
  (`NX_CUGRAPH_AUTOCONFIG=True` in the environment). Run `python3 utilities/gpu_probe.py --output receipts/gpu-probe.json`
  first: it records the device and whether any operation fell back to CPU; cite it. Report CPU and GPU
  timings per stage.
- **Nemotron retrieval (optional):** `python3 utilities/retrieve.py --query "..." --top 5 --output receipts/<fresh-name>.json`
  over `data/documents/` with Nemotron embed and rerank (models and endpoints in `models.json`; needs
  `NVIDIA_API_KEY` from the environment; an eval sandbox injects it). Each passage in the receipt carries its document, chunk and
  manifest metadata (`issued`, `supersedes`): cite them and prefer the current revision.
- **Auto Ontology (optional):** `python3 utilities/ontology_qa.py --question "..." --output receipts/ontology-<name>.json`
  asks a deployment that ingested `data/db/estate.sqlite` (needs `AUTO_ONTOLOGY_API_TOKEN` and
  `AUTO_ONTOLOGY_HOST`). Put the generated SQL from the receipt in the answer; compare its definitions with
  `ontology/semantic-model.json` and say where they differ.
- **Skills:** in `.agents/skills/`, where your harness finds them: `accelerated-computing-cudf` from the cuDF
  repository and `cugraph-graph-analysis` from this repository; `nvidia-ontology-query` from Auto Ontology's when
  Auto Ontology is listed.
