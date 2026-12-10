# Plan: scale and complexity to make each uplift provable

At today's sizes a coding agent can search, join and compute everything itself, so the components have little to add.
Each component needs the setting where that stops being true, run as paired agent runs and scored the same way.
Results so far are in the [README](../README.md#results-so-far-and-what-still-needs-to-run).

| Component | Why it doesn't show yet | Setting where it should | Metric | Units needed |
| --- | --- | --- | --- | --- |
| Retrieval | Questions share keywords with the answer; the corpora are small or the facts are named in the question | Supply chain `--preset large` (~8,000 documents) and `--render-scans` (notices only as images, needing parse); paraphrased questions; superseded near-duplicates; market's 1,608-document corpus with paraphrased Item 1.05 questions; a full 42 CFR corpus for provider billing | Checkpoints, q6 decision checks, time and tokens to a correct answer | 65 paired units to show 0.7 → 0.9 |
| Ontology | Rules can be inferred from the data, or Auto Ontology is compiled without the definitions | Opaque codes, 16+ tables, rules absent from the data (internal transfers, plan status, as-of measures), multi-hop joins; Auto Ontology with definitions loaded, against schema-only SQL with a value profile and against definitions as text | Accuracy on rule-dependent questions; latency, SQL attempts, turns | 78 to show 0.8 → 0.95; 143 for 0.85 → 0.95 |
| GPU (CUDA-X) | Data is too small; GPU start-up costs dominate | Market 10k–50k issuers (`scale_data.py`); provider billing 100k–1M providers; supply chain `--preset large` (2,000 sites, ~31M rows), including its allocation LP | Median of 5 timings with an interval on the ratio; scenarios evaluated and decision quality within a fixed planning window | 5 timing repeats on 3 datasets, CPU and GPU on the same host |
| Kumo | 11–12 labels | Several anchors and hundreds of labeled entities (provider billing at 10k providers; market backtests across anchors) | AUROC and precision@k against the rule baseline and a scikit-learn/cuML model, with intervals | 200+ labeled outcomes |

Units needed are for a two-sided paired test at α = 0.05 and 80% power
(`python3 evals/shared/uplift_stats.py --sample-size P_OFF P_ON`).

## Studies

Each study is a spec in [`studies/`](studies/), written before its runs: question, data command, seeds, repeats, arms
(including what to remove from the environment when a component is off), the score command and the analyses with their
planned effect. Change a spec only in a new, dated version, and report every analysis whatever its verdict.

| Study | Arms | Scale | Runs | Status |
| --- | --- | --- | --- | --- |
| [supply-chain-retrieval](studies/supply-chain-retrieval.json) | Python only · + Nemotron embed and rerank | Large preset, 16 retrieval checkpoints per seed, 5 seeds | 30 agent runs (two turns each) | **Run 2026-11-13** ([evidence](supply-chain-analytics-stack/evidence/study-sc-retrieval-2026-11-13/)): accuracy not shown (0.96 vs 0.94, interval −0.05 to 0); retrieval 32% slower |
| [supply-chain-ontology](studies/supply-chain-ontology.json) | Python only · + Auto Ontology with the governed definitions | Large preset, 16 ontology checkpoints per seed, 5 seeds | 30 agent runs | Needs an Auto Ontology deployment |
| [supply-chain-gpu-runtime](studies/supply-chain-gpu-runtime.json) | CPU · GPU (same host) | Large preset, 3 seeds | 5 timed repeats per arm and seed | Needs a GPU host; CPU side validated ([sizing](supply-chain-analytics-stack/evidence/gpu-benchmark-cpu-sizing-large.json)) |
| [market-gpu-runtime](studies/market-gpu-runtime.json) | CPU · GPU (same host) | 10k and 50k issuers, 3 seeds | 5 timed repeats | Needs a GPU host |
| [provider-billing-gpu-runtime](studies/provider-billing-gpu-runtime.json) | CPU · GPU (same host) | 100k and 1M providers | 5 invocations | Needs a GPU host |
| [cyber-retrieval](studies/cyber-retrieval.json) | retrieval none · nemotron (bm25 as a second treatment after); ontology schema, gpu cpu, model frontier fixed | Large preset (decision D-10), 4 deterministic tasks per seed (3 retrieval plus the urgent set), 6 seeds (24 units; 16 needed for 0.4 → 0.9) | 36 sandboxed agent runs (3 repeats) | Needs `NVIDIA_API_KEY`, a frontier key for Pi and the OpenShell host |
| [cyber-ontology](studies/cyber-ontology.json) | ontology schema · auto_ontology with the SOP definitions loaded; other arms fixed | Large preset (decision D-10), 5 deterministic tasks per seed (4 ontology plus the urgent set), 6 seeds (30 units; 23 needed for 0.5 → 0.9) | 36 sandboxed agent runs | Needs an Auto Ontology deployment (OD-02) |
| [cyber-model](studies/cyber-model.json) | model nemotron (`nemotron-3.5-super-vl-120b-a12b`, D-14) · frontier (`claude-opus-5-5`); retrieval nemotron, ontology schema, gpu cpu fixed | Large preset (decision D-10), 15 deterministic tasks per seed, 5 seeds (75 units; 65 needed for 0.7 → 0.9) | 30 sandboxed agent runs | Needs both model keys and the host |
| [cyber-gpu-runtime](studies/cyber-gpu-runtime.json) | CPU (pandas, NetworkX) · GPU (`cudf.pandas`, nx-cugraph), same host, outside the sandbox | Small, medium and large presets as a scaling curve (large is the main result), 3 seeds, per-stage and pipeline seconds | 5 timed repeats per arm, seed and preset | Needs the L40S host; the GPU agent arm is separate and blocked without GPU passthrough (OD-05) |

## How a study runs

1. **Data:** the spec's data command per seed. For supply chain, `--checkpoints study` asks 16 ontology and 16 retrieval
   checkpoints per seed (32, against 17 by default), so fewer seeds reach the units needed.
2. **Runs:** the spec's arms, repeats and harness. Agent runs save their traces beside the run as `RUN-turn1.jsonl`
   (analysis) and `RUN-turn2.jsonl` (checkpoints); benchmarks write their own result files.
3. **Rows:** `score_run.py OUT RUN... --rows rows.jsonl` (supply chain: one line per checkpoint plus wall clock, tool
   calls, tokens and cost from the trace), the supply-chain benchmark's `--rows`, or `shared/benchmark_rows.py` for the
   market and provider-billing benchmarks.
4. **Verdict:** `shared/uplift_stats.py SPEC rows.jsonl`. Accuracy is scored per (seed, checkpoint) by majority over
   repeats, paired across arms, with an exact McNemar test and a bootstrap interval over seeds. Time, tokens and cost
   are compared as ratios with a bootstrap over seeds and repeats. Each analysis ends *shown*, *not shown* (enough
   units, no clear difference) or *underpowered* (too few units to tell).

Rules for every comparison: pair the arms on the same units; 3 or more seeds and 3 repeats; keep only questions where
a shortcut answer is wrong; report provider failures, blocked components and rate-limit retries apart from accuracy;
an arm that used a switched-off component (`switched_off_but_used`) is void; take time from `timed.py` or the benchmark
and tokens from the harness trace.

**What the CPU sizing means for the GPU study.** On a laptop CPU, one warm pass of the supply-chain workload at the large
preset takes about 10.6 s (forecast 8.6 s, allocation LP with 134k variables 1.8 s). A GPU can save seconds per pass,
not minutes, so the planning-window study should count scenarios evaluated (hundreds of LP re-solves, forecast
variants) within a fixed time, not time one pass.

## Run order

1. ~~**supply-chain-retrieval**~~: run 2026-11-13. At 8,012 documents the agent's own search found every fact; the next
   retrieval study needs a setting that search cannot handle (below).
2. **supply-chain-ontology**, once Auto Ontology is deployed.
3. **The three GPU runtime studies**, on one GPU host.
4. Market and provider-billing retrieval and ontology studies, once their scale-ups below are built.
5. Kumo backtests.

The four cyber studies slot in as their blockers clear. The keys, the sandbox and an Auto Ontology deployment exist and
one pilot run per arm is recorded ([RESULTS.md](RESULTS.md)); what blocks the studies now is the providers. cyber-retrieval
needs an embed endpoint that holds for a large run (it timed out in three of four sandboxed runs), then bm25 as its second
treatment; cyber-model needs Nemotron's answers to grade (its pilot run finished in 52 minutes but 11 of its 19 answer files were not JSON
objects, so it needs an answer-format check in the agent's loop); cyber-ontology needs the runner failure of its pilot fixed; cyber-gpu-runtime has its benchmark (8.8× at large) and
needs the GPU arm rerun after the host's CDI check.

## Not built yet

These need more design before a spec can be written; each is a medium- or low-confidence step.

- **supply-chain-retrieval-scans**: the same arms plus parse, with `--render-scans` (supplier notices only as images), so
  the agent's own text search cannot read the cut or its correction. Parse is a direct model call (`nvidia/nemotron-3.5-parse`
  on build.nvidia.com's retrieval route), no SDK needed.
- The priority-one checkpoint as a count ("How many customers are priority-one accounts on ...?"): at the large preset
  the list has about 600 names and agents answered only the three amendment customers (20 of 30 runs).
- Paraphrased retrieval questions (supply chain, market) and superseded near-duplicate documents (supply chain): the
  setting where Nemotron might beat BM25.
- A full 42 CFR corpus for provider billing (like market's `build_corpus.py`).
- Auto Ontology with the definitions loaded, for market and provider billing.
- cuOpt for the allocation LP (the supply-chain benchmark saves its LP arrays beside the result for a cuOpt run).
- A planning-window harness: decision quality and scenarios evaluated within a fixed time.
- Kumo backtests with hundreds of labels.
