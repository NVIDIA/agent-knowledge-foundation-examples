# Supply chain on ERP-style data, definitions only in Auto Ontology (2026-11-14)

The example run as a user would (two-turn prompt, Pi 1.2.0 with `azure/anthropic/claude-opus-5-5`), one run per arm,
seed 3, large preset, generated with `--codes erp --no-sop`: the usual opaque codes, which an agent can infer from
the data, plus two realistic rules it cannot see in the data, only in the definitions (no SOP among the documents):
vendor consignment (special stock `K`) is not usable stock, and internal transfers (`INT` orders) are not demand. Three
ontology checkpoints test each rule, chosen where it changes the answer. Auto Ontology:
[PR #516](https://github.com/NVIDIA/auto-ontology/pull/516), the warehouse ingested and the definitions loaded
(`ontology/load_definitions.py`). Baseline: the same agent, prompt, data and skills without Auto Ontology.

| | Agent alone | + Auto Ontology |
| --- | --- | --- |
| Ontology checkpoints | 13/16: all three transfer questions answered with transfers counted as demand | **16/16** |
| Consignment questions | 3/3 (it read `K` as consignment from general knowledge of SAP codes) | 3/3 |
| Retrieval checkpoints | 16/16 | 15/16 (the priority-customer list read narrowly, as in earlier runs) |
| q6 decision checks | all pass | all pass |
| Wall clock, analysis turn | 15.4 min | 24.8 min |
| Tokens / cost | 4.9M / $2.05 | 7.3M / $2.65 |

All three checkpoints the arms disagree on favor Auto Ontology (+0.19), but three discordant pairs cannot reach the
spec's threshold (McNemar p = 0.25): the verdict is *not shown*. The consignment rule turned out to be guessable from
a well-known code; the transfer rule is the one only the definitions supplied.

Files: `spec.json`, `rows.jsonl`, `verdicts.json`, and `runs/` (RUNTIMES.md, answers, small outputs, metadata and
trace metrics for each run).
