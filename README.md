# Agent Knowledge Foundation examples

Business decisions an agent works through with the Agent Knowledge Foundation: Auto Ontology, Kumo, Nemotron
retrieval and the CUDA-X libraries (cuDF, cuML, cuGraph, cuOpt). Each example is a prompt and data for the agent
harness you already use, plus an eval kit that scores the run.

| Example | Business decision | What the agent answers | NVIDIA tools | Eval kit |
| --- | --- | --- | --- | --- |
| [Supply-chain allocation](examples/supply-chain-analytics-stack/) | A supplier cut the next shipment: how should sites share what arrives? | 6 questions: supply and supplier notices, today's plan, who falls short, demand and allocation, worse case or paid expedite, proposal for review | cuDF, cuGraph, cuML, cuOpt (labeled CPU analogs without a GPU) · Kumo · Nemotron parse, embed and rerank · Auto Ontology | [supply-chain-analytics-stack](evals/supply-chain-analytics-stack/) |
| [Market analysis](examples/market-analysis/) | What happened in a market, what comes next, and what does a disclosure rule require? | 6 questions: data profile, leaders and news, unusual sessions, who moves together, five-session outlook, SEC Form 8-K Item 1.05 | Auto Ontology text-to-SQL · cuDF, cuML, nx-cugraph (no code change) · Kumo · Nemotron embed and rerank | [market-analysis](evals/market-analysis/) |
| [Provider billing integrity](examples/provider-billing-integrity/) | Which providers should be referred for investigation, who is tied to them, and what policy supports acting? | 22 questions: related-entity cluster, top-level billing, decoys, Kumo audit risk against a rule baseline, 42 CFR policy, referral | Kumo · cuDF, cuGraph (nx-cugraph) · Nemotron embed and rerank · Auto Ontology | [provider-billing-integrity](evals/provider-billing-integrity/) |

Each example switches a component (retrieval, Auto Ontology, GPU) off and on between runs, so the same folder is the
demo and the eval. Data is synthetic; the rule and policy texts are public domain. Results are proposals for human
review: no approvals, bookings, releases or findings of fraud.

## Results so far, and what still needs to run

Each row is one comparison: the component off against on, same model and data. *n* counts scored units (question ×
seed, or task runs). *Shown* means the difference is clear at that *n*; *suggestive* means right direction, too few
units; *not shown* means no difference or the wrong one.

| Component | Example: what ran | Result | n | Status | Still to run |
| --- | --- | --- | --- | --- | --- |
| Retrieval: accuracy | Supply chain: controlled QA, 1,212 documents, 3 seeds | No documents 0/21 · BM25 18/21 · Nemotron 21/21 (only Nemotron finds the priority-customer amendments) | 21 | Shown vs none; vs BM25 on one question type | Agent runs at the large preset (below) |
| | Supply chain: agent, eval mode, one run per arm | 17/17 both; both q6 decisions sound; retrieval added ~112 s | 1 | Not shown | Agent pairs at the large preset, checkpoints in turn 2 |
| | Market: controlled QA, 1,608 SEC rule documents | No documents 9/11 · BM25 11/11 · Nemotron 11/11 | 11 | Suggestive vs none; BM25 = Nemotron | Paraphrased questions; agent pairs |
| | Provider billing: agents, 4 policy sections | No documents 0.62 · BM25 1.00 · Nemotron 1.00 | 8 | Suggestive vs none; BM25 = Nemotron | A full 42 CFR corpus; more repeats |
| Retrieval: efficiency | All | Not measured; retrieval adds time (+112 s in supply chain) | – | Not run | Time, tokens and tool calls to a correct answer |
| Ontology: accuracy | Supply chain: controlled QA, opaque codes, 3 seeds | Value profile 28/30 · definitions as text 29/29 · Auto Ontology 30/30 (+0.07, CI 0 to 0.17) | 30 | Not shown | More rule-dependent questions |
| | Supply chain: Auto Ontology vs schema-only SQL, 9 questions × 3 | 25/27 vs 21/27 (schema-only misses the spare-parts rule); 17/27 vs 19/27 without retries (provider stops) | 27 | Suggestive | Rule-dependent questions at scale |
| | Market: 7 definition-dependent questions | Schema + value profile 1/7 · definitions as text 7/7 (+0.86, CI 0.57 to 1.00; written for these questions) · Auto Ontology compiled 1/7, with definitions 3/7 (no SQL in 7/21 runs) | 7 | Definitions shown; Auto Ontology not | Auto Ontology with definitions loaded, repeated |
| | Provider billing: agents, 3 questions | Schema-only 6/6 · Auto Ontology 4/6 plus one blocked run | 6 | Not shown (worse) | Definitions loaded; more questions |
| Ontology: efficiency | Market, provider billing | Auto Ontology 32–553 s per question; one run hung for an hour | – | Negative today | Latency, SQL attempts, turns, tokens |
| GPU: runtime | Market: fixed workload, H100 | 36 issuers 0.1–0.4× · 10k issuers 1.4–9.6× · 50k issuers 5.9–13.5×; results agree | 5 repeats | Shown at scale | Agent CPU/GPU pairs at 10k–50k issuers |
| | Provider billing: fixed workload, H100 | 1k providers 0.5–0.8× · 10k 1.5–1.7× · 100k 1.8–4.1×; results agree | 1 per size | Shown at scale | 1M providers; agent pairs |
| | Supply chain | Never on a GPU; cuOpt never called (24 HiGHS solves, 11.9 s on CPU, medium preset) | – | Not run | cuOpt vs HiGHS at the large preset |
| GPU: decisions | All | Not measured | – | Not run | Decision quality within a fixed planning window |
| Kumo | Market, provider billing | Runs live; provider billing ranks the ring first, as does the rule baseline (11 findings) | 11–12 labels | Not shown | Backtests with hundreds of labels |

## Plan: scale and complexity to make each uplift provable

At today's sizes a coding agent can search, join and compute everything itself, so the components have little to add.
Each component needs the setting where that stops being true, run as paired agent runs and scored the same way.

| Component | Why it doesn't show yet | Setting where it should | Metric | Units needed |
| --- | --- | --- | --- | --- |
| Retrieval | Questions share keywords with the answer; the corpora are small or the facts are named in the question | Supply chain `--preset large` (~8,000 documents) and `--render-scans` (notices only as images, needing parse); paraphrased questions; superseded near-duplicates; market's 1,608-document corpus with paraphrased Item 1.05 questions; a full 42 CFR corpus for provider billing | Checkpoints, q6 decision checks, time and tokens to a correct answer | 64 paired units to show 0.7 → 0.9 |
| Ontology | Rules can be inferred from the data, or Auto Ontology is compiled without the definitions | Opaque codes, 16+ tables, rules absent from the data (internal transfers, plan status, as-of measures), multi-hop joins; Auto Ontology with definitions loaded, against schema-only SQL with a value profile and against definitions as text | Accuracy on rule-dependent questions; latency, SQL attempts, turns | 78 to show 0.8 → 0.95; 143 for 0.85 → 0.95 |
| GPU (CUDA-X) | Data is too small; GPU start-up costs dominate | Market 10k–50k issuers (`--scale`); provider billing 100k–1M providers; supply chain `--preset large` (2,000 sites, ~31M rows) with its allocation MILP on cuOpt | Median of 5 timings with an interval on the ratio; scenarios evaluated and decision quality within a fixed planning window | 5 timing repeats; 3 agent pairs per scale |
| Kumo | 11–12 labels | Several anchors and hundreds of labeled entities (provider billing at 10k providers; market backtests across anchors) | AUROC and precision@k against the rule baseline and a scikit-learn/cuML model, with intervals | 200+ labeled outcomes |

Rules for every comparison: write down the arms, metrics and thresholds before running; pair the arms on the same
(seed, question) units; use 3 or more seeds and 3 repeats, scoring each unit by majority; report bootstrap intervals
clustered by seed; keep only questions where a shortcut answer is wrong; report provider failures apart from accuracy;
take time from `timed.py` and tokens from the harness trace. Units needed are for a two-sided paired test at
α = 0.05 and 80% power.

**Run order.** (1) Supply chain at the large preset with scanned notices, two turns, arms Python only / + retrieval /
+ Auto Ontology. (2) Market at 10k issuers with the corpus and paraphrased questions, retrieval, ontology and GPU arms.
(3) Provider billing with a 42 CFR corpus and 100k providers. (4) cuOpt against HiGHS on the supply-chain MILPs,
then agent CPU/GPU pairs at scale. (5) Kumo backtests. Runs (1) to (3) need an NVIDIA API key and an Auto Ontology
deployment; (4) needs a GPU host with RAPIDS and cuOpt.

## Run an example

Start with the example's README: it has the quickstart, the prompt and the runtimes it can use. Python 3.12 runs
every example on CPU; an NVIDIA API key adds Kumo and Nemotron, an Auto Ontology deployment adds the ontology, and a
GPU with RAPIDS and cuOpt adds the accelerated paths. Never give the agent `evals/`: it holds the reference answers.

## Layout

| Folder | Contents |
| --- | --- |
| `examples/<name>/` | What the agent sees: prompt, data or data generator, runtimes, utilities |
| `evals/<name>/` | Scoring, reference answers, studies and recorded runs; kept away from the agent |
| `skills/`, `scripts/analytics_skill_*.py` | NVIDIA library skills and the snapshot tool that copies the selected ones into a run |
| `scripts/run_kumo_relbench.py` | The hosted-Kumo route adapter the supply-chain example uses |
| `tests/` | Offline tests for all three examples: `pip install -r requirements-dev.txt && python3.12 -m pytest tests` |

## Provenance

Copied from [`NVIDIA-dev/agentic-analytics-experiments`](https://github.com/NVIDIA-dev/agentic-analytics-experiments):
supply-chain allocation and market analysis at `568185e` (main), provider billing integrity at `8db8694`
([PR #17](https://github.com/NVIDIA-dev/agentic-analytics-experiments/pull/17)). Changes in this copy: links to
files that stayed behind point to the source repository, four study scripts take paths from the environment instead
of a local machine, and archived skills are left out. The cuDF, cuML and cuGraph skills are snapshots of upstream
skill proposals that were not merged upstream; the cuOpt and ontology skills come from merged upstream sources.
