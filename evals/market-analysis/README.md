# Eval kit for the market analysis example

Measures what the [example](../../examples/market-analysis/README.md) can show: whether a run's answers are right and used
each component, and how much **ontology**, **retrieval** and **GPU acceleration** add. The example runs without this kit, and
the agent never sees it: it holds the answer key, the checker and the gold answers. Inputs are synthetic (the rule texts are
real) and results are directional.

| Measure | Files | How it works | Recorded result |
|---|---|---|---|
| Full-run quality | [`evaluate_run.py`](evaluate_run.py) (uses [`check_run.py`](check_run.py), [`utilities/evaluate.py`](utilities/evaluate.py), [`evals.json`](evals.json)) | An agent runs the example in a run directory from `prepare_run.py`; then `python3 evaluate_run.py RUN_DIR OUT_DIR --judge MODEL` runs the independent checks, builds the judge's episode from the run's answers and receipts, and calls a separate model judge | [STATUS.md](STATUS.md) |
| Off vs on, from the example | `evaluate_run.py RUN_ON OUT --baseline RUN_OFF` | Two runs of the example that differ in one `prepare_run.py` switch (`--ontology off`, `--retrieval none`, `--gpu off`, `--scale N`): the checks, judge and analysis time of each, and the difference | [STATUS.md](STATUS.md) |
| Ontology uplift | [`uplift/ontology_uplift.py`](uplift/ontology_uplift.py) | Schema + value profile, the same + definitions as text, and Auto Ontology without and with the definitions, on qualified questions | [below](#ontology) |
| Retrieval uplift | [`uplift/retrieval_uplift.py`](uplift/retrieval_uplift.py) | No documents vs BM25 vs Nemotron embed + rerank over 725 sections of 17 CFR Parts 229 and 240 | [below](#retrieval) |
| GPU acceleration | [`gpu/`](gpu/) | A fixed analysis workload for Questions 2 to 4 on CPU (pandas, scikit-learn, NetworkX) vs GPU (cuDF, cuML, nx-cugraph) at 36, 10,000 and 50,000 issuers, warm and in-process, with a result-equality check | [below](#gpu-acceleration) |

Principles, as in the [supply-chain kit](../supply-chain-analytics-stack/README.md):
- Deterministic verifiers come first; the model judge grades only prose and evidence.
- Health (provider failures, timeouts) is reported apart from accuracy.
- Questions are qualified: the answer a reasonable shortcut gives must be wrong.
- Gold answers stay evaluator-only. A unit is one question, scored by majority over its repeats; intervals are bootstrap 95%
  over units ([`uplift/aggregate.py`](uplift/aggregate.py)).

## Full-run quality

`check_run.py` recomputes every number against [`answer-key.json`](answer-key.json), which [`oracle.py`](oracle.py) rebuilds
from the example's CSVs, and checks each component's receipt: Auto Ontology's SQL, the engine `accelerate.py` gave each
analysis script (the GPU when the machine has one and the GPU switch is on, matched against `outputs/timings.jsonl`), the
Kumo graph's cutoff, the retrieved passage holding the quoted rule. The agent chooses its own methods, so Question 3 is scored
against the planted truth, not a reference method: at least 3 of the 12 planted news shocks must be in its top 10 (per-issuer
z-scores and an isolation forest find 4 to 7; a PCA reconstruction error finds none, since the shocks lie along the main
component). It reads the run's `settings.json`: a component switched off must be answered as off, and a run on scaled data is
checked against a key `oracle.py --data RUN/data` builds (which `evaluate_run.py` does; scaled data has no planted truth, so
that Question 3 check drops out). The key's floats are rounded to 12 decimal places, so a rebuild on another platform matches
exactly; the checker's tolerances are far wider. [`selftest.py`](selftest.py) proves it passes good answers and rejects corrupted, degenerate,
malformed and forged ones. [`generator/`](generator/) rebuilds the example's data byte-identically and records which news
items are planted. [`STATUS.md`](STATUS.md) is the verification log.

```bash
python3 evals/market-analysis/selftest.py
python3.12 examples/market-analysis/utilities/prepare_run.py /tmp/run          # then an agent answers the RUNBOOK in /tmp/run
python3 evals/market-analysis/evaluate_run.py /tmp/run /tmp/run-eval --judge nvidia/nemotron-3-ultra-550b-a55b
```

## Off vs on, from the example

The example is the demo and the eval: `prepare_run.py` writes `settings.json`, which the agent, the example's utilities and
this kit all read. Prepare two run directories that differ in one switch, have the same agent answer the RUNBOOK in each,
and compare:

```bash
python3.12 examples/market-analysis/utilities/prepare_run.py /tmp/on
python3.12 examples/market-analysis/utilities/prepare_run.py /tmp/off --retrieval none   # or --ontology off, --gpu off
python3 evals/market-analysis/evaluate_run.py /tmp/on /tmp/eval --judge MODEL --baseline /tmp/off
```

| Component | On | Off | What the comparison shows |
|---|---|---|---|
| Retrieval (Q6) | `--retrieval nemotron` (or `bm25`), `--documents rules` or `corpus` (725 CFR sections) | `--retrieval none` | whether the quoted deadline and its conditions come out right without the text |
| Ontology (Q1) | `--ontology on`, or `definitions` after `uplift/push_definitions.py` | `--ontology off` | whether Auto Ontology's SQL gets the sector numbers right, with and without the definitions |
| GPU (Q2-Q4) | `--gpu auto` | `--gpu off` | the same scripts' time on each device (`outputs/timings.jsonl`); add `--scale 10000` (with `--ontology off`) for a size where the GPU pays off |

`summary.json` gains `comparison`: the settings that differ, each question's checks passed in both runs, the checks gained
and lost, both judge verdicts and both runs' analysis time. One pair of runs is one agent's choices, so it shows a component
working (or not) end to end; the studies below repeat each comparison under control.

## Ontology

Seven qualified questions ([`uplift/ontology_questions.py`](uplift/ontology_questions.py)) need a definition the schema
and values do not state: a return over "the N sessions ending D" starts from the close before the window, daily volatility is
the sample standard deviation, and each declared peer pair is stored twice. Every arm writes or gets one SQL query, run on
the same SQLite database; the model is `nvidia/nemotron-3-ultra-550b-a55b`, the one Auto Ontology reasons with.

**Results** ([evidence](evidence/uplift-results.json)): 7 questions, 3 repeats, majority per question (a tie counts as
wrong); Auto Ontology deployed with Docker Compose on the example's database (see [STATUS.md](STATUS.md)). A run that returns
no SQL is wrong; only HTTP and timeout errors count as provider failures.

| Arm | Questions correct | vs schema + profile | Shortcut answers | Runs with no SQL | Provider failures |
|---|---|---|---|---|---|
| Schema + value profile | 1/7 | baseline | 12/21 runs | 0/21 | 0/21 |
| Schema + profile + definitions supplied as text | 7/7 | +0.86 [0.57, 1.00] | 0/21 | 0/21 | 0/21 |
| **Auto Ontology**, as compiled from the database | 1/7 | +0.00 [-0.43, 0.43] | 6/21 | 7/21 | 0/21 |
| **Auto Ontology** + the same definitions as term and column descriptions | 3/7 | +0.29 [0, 0.71] | 5/21 | 7/21 | 0/21 |

- **The definitions decide these questions, and they were written for them.** Each of the six definitions
  ([`uplift/ontology_definitions.json`](uplift/ontology_definitions.json)) states one rule a question needs, so the
  "definitions as text" arm measures what the knowledge is worth, close to an upper bound, not what any component delivers.
  Without them the model takes the shortcut in more than half its runs (both directions of a peer pair, a return from the
  window's first close, the population standard deviation).
- **Auto Ontology does not supply that knowledge by itself:** compiled from the data alone it scores like the baseline
  (1/7), with the same shortcuts. With the definitions added as descriptions it reaches 3/7: still counting each peer pair
  twice, and returning no SQL in a third of its runs. Here, the same model given the definitions directly did better than
  Auto Ontology given them as descriptions.
- One question (an issuer's peer count) was dropped after review because the natural query already gives gold; its runs
  stay in the evidence and out of the totals.

```bash
python3 evals/market-analysis/uplift/ontology_uplift.py DB.sqlite OUT --arms schema_profile,schema_definitions
python3 evals/market-analysis/uplift/ontology_uplift.py DB.sqlite OUT --arms auto_ontology --token-file TOKEN
python3 evals/market-analysis/uplift/push_definitions.py TOKEN apply BACKUP.json   # then --arms auto_ontology_definitions; revert after
```

## Retrieval

[`build_corpus.py`](../../examples/market-analysis/utilities/build_corpus.py) (in the example, where it is the
`--documents corpus` switch) fetches 17 CFR Part 229 (Regulation S-K) and Part 240 (Exchange Act rules)
from the eCFR as of 2026-08-17 and adds the example's Form 8-K Item 1.05 text: 725 sections in 1,608 chunks, far more than a
prompt holds. Eleven questions ([`uplift/retrieval_questions.json`](uplift/retrieval_questions.json)) each have a number quoted
in one section as gold. The answer model sees no documents, BM25's top five, or Nemotron's top five (embed top 30, rerank).

**Results** ([evidence](evidence/uplift-results.json)): 11 questions, 3 repeats; answer model
`nvidia/nemotron-3-ultra-550b-a55b`, embedder `nvidia/nemotron-3.5-embed-1b` (the one in `models.json`, sent one input per
request: it answered some multi-input batches with HTTP 500), reranker `nvidia/nemotron-3.5-rerank-8b`.

| Arm | Questions correct | vs no documents | Needed section in top 5 | Provider failures |
|---|---|---|---|---|
| No documents | 9/11 | baseline | — | 0/33 |
| BM25 | **11/11** | +0.18 [0, 0.45] | 100% | 0/33 |
| Nemotron embed + rerank | **11/11** | +0.18 [0, 0.45] | 100% | 0/33 |

- **The model already knows most of these rules.** Retrieval matters where its memory is stale or thin: the Schedule 13D
  deadline (it answers 10 business days, the rule before the 2023 amendment; the current text says five) and the 120-day cap
  on a trading plan's cooling-off period (it answers 90). Retrieval fixes both.
- **BM25 matches Nemotron here,** because the questions use the rules' own wording. A study that separates them needs
  questions phrased away from the rules' wording.

```bash
python3 examples/market-analysis/utilities/build_corpus.py CORPUS   # needs the network
python3 evals/market-analysis/uplift/retrieval_uplift.py CORPUS OUT  # NVIDIA_API_KEY
```

## GPU acceleration

[`scale_data.py`](../../examples/market-analysis/utilities/scale_data.py) (the example's `--scale` switch) writes the example's
tables at any number of issuers; [`gpu/benchmark.py`](gpu/benchmark.py) loads them once and times a fixed workload,
[`gpu/market_analytics/`](gpu/market_analytics/) (a market scan, news alignment, a PCA anomaly scan and PageRank over peers,
the analyses Questions 2 to 4 ask for, written once for pandas, scikit-learn and NetworkX and for cuDF, cuML and nx-cugraph),
over every issuer, five calls each, on one engine; [`gpu/compare.py`](gpu/compare.py) checks the engines agree and computes speedups. One H100
NVL; RAPIDS 26.06, pandas 2.3, scikit-learn 1.9, NetworkX 3.6
([evidence](evidence/gpu-acceleration.json)). The engines' results agree within tolerance at every scale: the same
ranking (top 50) with values within a relative 1e-6, the same news summaries, the same anomaly top ten (one row may differ)
with scores within 1e-3, and the same top five central issuers and strongest pairs.

| Scale | Price rows | Load, CPU → GPU | Warm speedup: scan · news · anomaly · PageRank |
|---|---:|---|---|
| 36 issuers (the example) | 6 K | 0.05 s → 1.1 s | 0.23× · 0.14× · 0.39× · 0.10× (GPU slower) |
| 10,000 issuers | 1.7 M | 5.5 s → 1.5 s | 3.2× · 1.4× · 9.6× · 1.8× |
| 50,000 issuers | 8.3 M | 22.4 s → 4.3 s | 10.7× · 5.9× · 13.5× · 6.4× |

At the example's size the GPU only adds overhead; the benefit appears with scale, most for the PCA anomaly scan. The first
call on the GPU also pays one-time compilation, so a single cold call (as in one `accelerate.py run` at the example's size)
does not show it. A fixed workload isolates the engine; the example's `--gpu off` comparison times whatever scripts the agent
wrote, so it shows the effect on a real run.

```bash
python3.12 examples/market-analysis/utilities/scale_data.py DIR --issuers 50000
python3.12 evals/market-analysis/gpu/benchmark.py DIR cpu.json --engine cpu
python3.12 evals/market-analysis/gpu/benchmark.py DIR gpu.json --engine gpu
python3 evals/market-analysis/gpu/compare.py results.json cpu.json gpu.json
```

## Limits

- One synthetic dataset, seven ontology questions with definitions written for them, and eleven retrieval questions: the
  results are directional, not a benchmark.
- These studies are model-only scripts. Whole agent runs with a component switched off are one pair at a time
  (`--baseline`), not yet repeated enough to give an interval.
- The retrieval questions use real rules that models may already know; the no-documents arm shows which ones need retrieval.
- The GPU study times a fixed workload, not an agent's whole run, on one GPU model.
- `repeats` and the model are fixed per run; change them on the command line and record them with the result.
