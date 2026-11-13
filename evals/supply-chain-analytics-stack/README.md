# Eval kit for the supply-chain analytics stack example

Measures what the [example](../../examples/supply-chain-analytics-stack/README.md) can show: answer
quality, uplift from ontology and memory, model differences and (with a GPU) acceleration.
It reads the example's `scenario.json` and `models.json`. The example runs without this kit;
only its optional ontology layer uses the catalog builder in [`ontology/`](ontology/README.md). Inputs are synthetic and results are directional.

| Measure | Folder | How it works | Recorded results |
| --- | --- | --- | --- |
| Full-run quality | [`evaluate_run.py`](evaluate_run.py) (uses [`check_run.py`](check_run.py), `utilities/evaluate.py`, `evals.json`) | An agent runs the example; then `python3.12 evaluate_run.py RUN_DIR OUT_DIR --judge MODEL [--trace events.jsonl]` runs independent checks and a separate model judge | [Runs 1–5](evidence/) |
| Eval mode (agent runs) | [`enterprise/score_run.py`](enterprise/score_run.py) | The example on enterprise data, run with one `RUNTIMES.md` line switched off and on (retrieval, Auto-Ontology, GPU); checkpoint answers (asked after the analysis) scored against truth, shortcuts flagged, the q6 decision checked against the same facts, seconds per script from `timed.py` | [evidence/eval-mode](evidence/eval-mode/) |
| Memory uplift | [`memory/`](memory/README.md) | Setup → uncued transfer → boundary, with and without memory; first decision scored | [`memory/results.json`](memory/results.json) |
| Ontology uplift | [`ontology/`](ontology/README.md) | Schema-only SQL vs native Auto-Ontology on qualified questions | [`evidence/native-ontology-sql`](evidence/native-ontology-sql/results.json) |
| Repeatable rollouts, models, training signal | [`gym/`](gym/README.md) | NeMo Gym environments for the decisions and the six questions; native profile/reverify | [`evidence/gym-v3.json`](evidence/gym-v3.json), [`training-prep.json`](evidence/training-prep.json) |
| Ontology + retrieval on enterprise data | [`enterprise/`](enterprise/README.md) | Generated database + documents with qualified questions and validated gold; uplift runs with and without each layer | [v2](evidence/enterprise-uplift-v2/results.json): ontology +0.07 [0, 0.17] over a fair baseline; retrieval 0/21 → BM25 18/21 → Nemotron 21/21 |
| Retrieval models | [`retrieval/`](retrieval/README.md) | Old vs new Nemotron embed/rerank/parse, standalone and in Auto-Ontology | [`evidence/retrieval-models`](evidence/retrieval-models/results.json) |
| GPU acceleration | example + GPU host | Eval mode with the GPU line on `--preset large` (or a scaled scenario): the same agent-written scripts on CPU controls vs GPU, seconds by backend | Pending a GPU host |

Principles:
- Deterministic verifiers come first; model judges grade only prose.
- Health (provider stops, timeouts) is reported apart from accuracy.
- Tasks are qualified, meaning a shortcut answer must fail.
- Expected answers stay evaluator-only.

**Where this should live:** the Gym environments belong upstream in NeMo Gym, and the ontology
comparison as a `supply_mvp` dataset in `ontology-sql-eval`. The memory tasks belong with the
memory team's benchmark. What stays here is thin glue and recorded results.

[`docs/`](docs/) holds the working plan and iteration history.
