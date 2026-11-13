# Enterprise dataset: ontology and retrieval uplift

The example's [`generate_data.py`](../../../examples/supply-chain-analytics-stack/generate_data.py) builds a larger
dataset for the same decision: a warehouse database plus a document corpus, with evaluator-only truth
in `OUT/truth/truth.json`. Each question there is *qualified*: it records the shortcut answer an agent gets
without the needed knowledge, and the shortcut differs from gold.

| Kind | Needs | Shortcut that fails |
| --- | --- | --- |
| Ontology (`O-*`) | Governed definitions: usable stock (status AV, cases converted, location aliases), firm demand (status F, due by need-by), current plan (latest APPROVED) | Sum every status and unit; count every order line; take the newest plan |
| Retrieval (`R-*`) | Documents: the formal supplier cut and its correction (ignoring an informal email), contract amendments by effective date, quote validity | Trust the stale shipment table, the tier column, every quote |

- `validate_truth.py OUT` recomputes every gold answer, and the decision truth `score_run.py` checks q6 against,
  from the governed SQL (`OUT/ontology/custom_analyses.json`) and the documents. Small and medium presets: 12/12.

**Results (v2)** ([evidence](../evidence/enterprise-uplift-v2/results.json)): opaque ERP-style codes,
medium preset, seeds 7/11/23, 3 repeats. A unit is a (seed, question) pair scored by majority vote;
intervals are bootstrap 95% over units.

| Study (model) | Baseline | With the layer | Difference |
| --- | --- | --- | --- |
| Ontology (Opus 5.5) | Value profile 28/30 | + definitions as text 29/29 · Auto-Ontology (definitions only) 30/30 | +0.07 [0, 0.17] |
| Retrieval (GPT-5.6 Sol) | No documents 0/21 · BM25 18/21 | Nemotron embed + rerank 21/21 | vs none +1.00; vs BM25 +0.14 (priority question only) |

- **Ontology:** once the model can see data values, governed definitions add a small, uncertain gain. It
  is concentrated where a rule cannot be inferred from the data: firm demand excludes internal transfers
  (runs: profile 29/36, definitions 36/36, Auto-Ontology 34/36). Definitions in the prompt and Auto-Ontology
  performed alike.
- **Retrieval:** documents are essential. BM25 handles code-free supply, correction and quote questions;
  only semantic retrieval finds the priority-customer amendments (BM25 0/3 units, Nemotron 3/3).
- **Earlier v1 claims (PR #10) are withdrawn.** The causes:
  - a strawman ontology baseline that never saw data values;
  - a circular ontology arm, whose governed analyses were the gold queries;
  - code-leaking questions;
  - pseudoreplicated statistics.

How v2 is built:
- **Ontology arms** (same model, same data access): value profile; value profile plus definitions as text;
  Auto-Ontology with definitions only, no pre-written analyses. Opaque ERP-style codes are the main condition.
- **Retrieval arms:** none / BM25 / Nemotron. Questions use descriptions rather than codes, and the
  correction sets a third quantity.
- **Questions:** chosen at random among qualified candidates; answers must be one scalar.
- **Statistics:** scored per (seed, question) by majority over repeats, with bootstrap intervals and paired
  differences. Provider failures are reported apart from accuracy.
- **Limits:** synthetic data, one domain and size, one model per study; 30 ontology and 21 retrieval units.

Scripts:
- `score_run.py OUT RUN_DIR...`: scores agent runs of the example (eval mode): `answers/checkpoints.json` (second
  turn) against `OUT/truth/` with shortcuts flagged; `answers/q6.json` and its allocation file against the corrected
  cut, valid quotes and priority-one need; seconds per script from `outputs/timings.jsonl` (written by `timed.py`).
  Runs without that file fall back to the agent's own time records, marked unverified.
- `ontology_uplift.py OUT RESULTS_DIR repeats [arms]`: run it in an Auto-Ontology environment whose catalog
  `warehouse` was built from `OUT/data/warehouse.sqlite` and `OUT/ontology/metadata.json` only.
- `retrieval_uplift.py OUT RESULTS_DIR repeats [arms]`: needs `NVIDIA_INFERENCE_*`; `ANSWER_MODEL` selects
  the answer model.
- `aggregate.py RESULTS_DIR...`
