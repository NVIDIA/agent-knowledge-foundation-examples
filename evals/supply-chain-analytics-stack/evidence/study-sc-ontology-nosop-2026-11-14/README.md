# Supply chain with the definitions only in Auto Ontology (2026-11-14)

The example run as a user would (two-turn prompt, Pi 1.2.0 with `azure/anthropic/claude-opus-5-5`), on data generated
with `--no-sop`: the SOP that defines the opaque codes is left out of the documents, so the definitions exist only in
Auto Ontology. Auto Ontology: [PR #516](https://github.com/NVIDIA/auto-ontology/pull/516) (ReAct answer flow), local
Docker, the seed-3 warehouse ingested, and the generator's governed definitions loaded as certified table and column
descriptions (`ontology/load_definitions.py`). One run per arm, seed 3, large preset.

| | Python only | + Auto Ontology |
| --- | --- | --- |
| Ontology checkpoints | 15/16: counted internal stock transfers (`INT` orders) as demand, 111 instead of 43 | **16/16** |
| Retrieval checkpoints | 16/16 | 16/16 |
| q6 decision checks | all pass | all pass |
| Wall clock, analysis turn | 12.3 min | 17.4 min |
| Tokens / cost | 2.8M / $1.64 | 5.8M / $2.38 |

Without the definitions the agent inferred most codes from the data itself (status 10 as usable, `R` as firm, cases
converted), but a rule the data cannot reveal, that `INT` orders are internal transfers, came only from Auto Ontology.
It cost about 40% more time and twice the tokens. One run per arm: `uplift_stats.py` reads it as underpowered.

Files: `spec.json`, `rows.jsonl`, `verdicts.json`, and `runs/` (RUNTIMES.md, answers, small outputs, metadata and
trace metrics for each run).
