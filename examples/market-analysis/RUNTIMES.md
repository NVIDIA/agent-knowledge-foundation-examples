# Available runtimes and this run's settings

Read `settings.json` first: it sets each switch for this run (`prepare_run.py` wrote it). Delete the lines below for
anything you don't have. Use only what is listed; a runtime that is missing or switched off is reported as blocked or off,
never replaced by an invented result. Credentials are in the environment; never print or write them. Work only inside the
run directory.

- **Python (always):** `python3.12` with pandas, numpy, NetworkX and scikit-learn (`utilities/requirements.txt`). Write the
  analyses for Questions 1 to 4 as short scripts in `scripts/` and run each with
  `python3.12 utilities/accelerate.py run scripts/<name>.py`. Start the run with
  `python3.12 utilities/accelerate.py status --out answers/environment.json`.
- **GPU (optional):** RAPIDS (`utilities/requirements-gpu.txt`). Nothing changes in your scripts: `accelerate.py run` puts
  cuDF, cuML and nx-cugraph under pandas, scikit-learn and NetworkX when the machine can use them and `settings.json` has
  `"gpu": "auto"`. Inside a script, `json.loads(os.environ['ACCELERATE_ENGINE'])` is the engine receipt to copy into the
  answer; each run's time goes to `outputs/timings.jsonl`.
- **Auto Ontology (Question 1),** when `"ontology"` is `on` or `definitions`:
  `python3 utilities/ontology_ask.py "<question in business terms>" --output receipts/q1-ontology.json`, with
  `AUTO_ONTOLOGY_API_URL` and `AUTO_ONTOLOGY_API_TOKEN` (or `AUTO_ONTOLOGY_TOKEN_FILE`). An MCP client signed in to Auto
  Ontology (`ask_question`) is equivalent. A question can take several minutes. When `"ontology"` is `off`, do not use it.
- **NVIDIA models (Question 6):** `NVIDIA_API_KEY`; ids in `models.json`. When `"retrieval"` is `nemotron` or `bm25`:
  `python3 utilities/retrieve.py --query "<question>" --output receipts/q6-retrieval.json` (the document set and method come
  from `settings.json`). When it is `none`, answer from what you know and say so.
- **Kumo (Question 5),** when `"kumo"` is `on`: `python3.12 utilities/kumo_predict.py --output receipts/q5-kumo.json`
  (`kumo-relational-client`, `NVIDIA_API_KEY`).
- **Skills:** in `.agents/skills/`, where your harness finds them: the cuDF, cuML and Auto Ontology skills from those
  libraries' repositories, and `kumo-prediction` and `cugraph-graph-analysis` from this repository.
