# Study: supply-chain retrieval at the large preset (2026-11-13)

The first run of a study spec written before its runs ([`spec.json`](spec.json), a copy of
[`evals/studies/supply-chain-retrieval.json`](../../../studies/supply-chain-retrieval.json)). **Question:** do Nemotron
embed and rerank make a coding agent's supply-chain analysis more accurate, or cheaper, than searching the documents
itself?

**Setup.** `generate_data.py --preset large --codes opaque --checkpoints study`, seeds 3, 11, 23, 31 and 47: 2,000 sites,
31M sales-history rows and 8,012 documents per seed, with 16 ontology and 16 retrieval checkpoints. Pi 1.2.0 with
`azure/anthropic/claude-opus-5-5`, two turns per run (the analysis, then the checkpoints after the answers were made
read-only), 3 repeats per arm and seed: 30 runs, 3 at a time, arms interleaved in a fixed random order
([`run_study.py`](../../enterprise/run_study.py)).

| Arm | `RUNTIMES.md` | The agent's tools |
| --- | --- | --- |
| `python-only` | Python and Skills | No NVIDIA keys (nor the harness's model key) and no outbound network (`sandbox-exec`) |
| `embed,rerank` | Python, Embed, Rerank and Skills | `NVIDIA_INFERENCE_*` and the network; no harness model key |

## Results

[`verdicts.json`](verdicts.json), from [`uplift_stats.py`](../../../shared/uplift_stats.py) over [`rows.jsonl`](rows.jsonl):

| Analysis | Python only | + Nemotron embed and rerank | Difference (95% interval) | Verdict |
| --- | --- | --- | --- | --- |
| **Retrieval checkpoints** (primary; 80 paired units, majority of 3) | 0.9625 | 0.9375 | −0.025 (−0.05 to 0.00); McNemar p = 0.5 | **Not shown** |
| Wall clock, analysis turn (median per run) | 15.4 min | 21.1 min | ratio 1.32 (1.10 to 1.67) | **Worse**: retrieval is slower |
| Tokens (median per run) | 4.7M | 4.3M | ratio 0.96 (0.70 to 1.26) | Not shown |
| Cost (median per run) | $2.25 | $2.24 | – | Same |

Also measured: ontology checkpoints 240/240 in both arms; every q6 decision sound in all 30 runs (cut cells within
supply, the correction shown, nothing beyond supply and valid quotes, priority-one need filled 100%); no switched-off
component used; rate-limit back-off alike in both arms (median 18 s and 16 s per run). Retrieval runs spent a median
112 s calling the hosted models (embedding the 8,012 documents) and 144 s in their scripts, against 48 s without.
The whole study cost about $67.

*Worse* was added to `uplift_stats.py` after this run, to name an interval that excludes no effect in the wrong
direction; under the spec's rule the wall-clock analysis reads *not shown* (no improvement), with the same numbers.

## What it means

- **At 8,012 documents a coding agent does not need retrieval to find the facts.** Without embed and rerank it read
  the documents with its own scripts and found the supply cut, its correction, the valid quotes and the contract
  amendments as reliably as with them. The interval rules out any accuracy gain in this setting (its upper bound is 0).
  Retrieval cost about a third more wall clock for the same tokens and cost.
- **The only misses are one question, read narrowly in both arms.** At the large preset "Which customers are
  priority-one accounts on 2026-11-02?" has about 600 names (every tier P1 customer plus three by amendment). In 20 of
  the 30 runs the agent answered only the three amendment customers, which it had found; those runs are scored wrong.
  It is a wording and scale problem in the generator's question, not retrieval: a count ("How many customers are
  priority-one accounts on ...?") would test the same fact.
- **The planned effect (0.7 to 0.9) did not exist here:** the baseline was at the ceiling. The setting where
  retrieval should matter is one the agent's own search cannot handle: notices only as images (`--render-scans`, which
  needs parse), or questions phrased away from the documents' words.

## Files

`spec.json` (the spec as run), `verdicts.json`, `rows.jsonl` (one line per checkpoint and efficiency metric),
`scores-SEED.json` (`score_run.py` per seed), `truth/` (each seed's truth and the checkpoints as asked), and `runs/RUN/`
with `RUNTIMES.md`, `answers/`, `scripts/`, the small JSON outputs and `timings.jsonl`, `run.meta.json` (exit codes,
turn times, Pi version) and `trace-metrics.json` (from the Pi traces). Not kept: the data (regenerate from the
preset and seed), the CSV and array outputs (3.5 GB) and the raw traces (214 MB).
