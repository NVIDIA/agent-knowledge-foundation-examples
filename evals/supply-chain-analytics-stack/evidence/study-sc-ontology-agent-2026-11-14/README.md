# Supply chain with Auto Ontology, run as a user would (2026-11-14)

One run of the example's two-turn prompt (`PROMPT-enterprise.md`, then the checkpoints) with the Auto Ontology line in
`RUNTIMES.md`: Auto Ontology from [NVIDIA/auto-ontology PR #516](https://github.com/NVIDIA/auto-ontology/pull/516) (the
ReAct answer flow), local Docker, the seed-3 warehouse ingested (large preset, opaque codes). Pi 1.2.0 with
`azure/anthropic/claude-opus-5-5`. Baseline: the three seed-3 Python-only runs of the
[retrieval study](../study-sc-retrieval-2026-11-13/) (same data, prompt, model and harness).

| | Auto Ontology (1 run) | Python only (3 runs) |
| --- | --- | --- |
| Ontology checkpoints | 16/16 | 16/16 each |
| Retrieval checkpoints | 16/16 | 16/16 each |
| q6 decision checks | all pass | all pass |
| Wall clock, analysis turn | 15.8 min | 15.1–19.1 min |
| Tokens | 3.5M | 4.4–6.2M |
| Cost | $1.84 | $2.09–2.50 |

The agent asked Auto Ontology its five headline Q1 facts, read the SQL and rows, and found all five matched its own
pandas results (`run/answers/q1.md`, `run/outputs/q1_ontology_receipts.json`). Accuracy cannot differ here: without
Auto Ontology the agent reads the definitions in the SOP among the documents and already scores 16/16. Fewer tokens
and lower cost than every baseline run is suggestive only (one run).

Files: `spec.json`, `rows.jsonl` (this run and the three baseline runs, from `score_run.py --rows`), and `run/` (its
`RUNTIMES.md`, answers, scripts, small outputs, run metadata and trace metrics).
