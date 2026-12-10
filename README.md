# Agent Knowledge Foundation examples

NVIDIA Agent Knowledge Foundation is a set of open models and accelerated CUDA-X libraries that help enterprise AI
agents turn company data into knowledge. With it, agents can retrieve relevant context, give answers grounded in
company data, analyze and predict outcomes, and optimize actions. The components are modular: teams can adopt any one
on its own or combine them, and none requires replacing an existing data platform, ontology, vector database, or agent
framework.

This repository holds business decisions an agent works through with those components. Each example is a prompt and
data for the agent harness you already use, plus an eval kit that scores the run. Its goals:

- **Show how to use the Agent Knowledge Foundation components** in actual business analysis and decision-making
  workflows.
- **Show each component's value with real run evidence.** Measure accuracy, efficiency, and performance for Auto
  Ontology, Nemotron Parse, Embed, and Rerank, Kumo models, and CUDA-X (cuDF, cuML, cuGraph, cuOpt). Use each
  component only where it naturally helps answer the business question, without forcing it into an example.
- **Runnable by an external developer** with one build.nvidia.com key in any coding harness.
- **Lightweight,** with few files and little code per example and the eval tooling kept separate.

| Example | Business decision | What the agent answers | NVIDIA tools | Eval kit |
| --- | --- | --- | --- | --- |
| [Supply-chain allocation](examples/supply-chain-analytics-stack/) | A supplier cut the next shipment: how should sites share what arrives? | 6 questions: supply and supplier notices, today's plan, who falls short, demand and allocation, worse case or paid expedite, proposal for review | cuDF, cuGraph, cuML, cuOpt (labeled CPU analogs without a GPU) · Kumo · Nemotron parse, embed and rerank · Auto Ontology | [supply-chain-analytics-stack](evals/supply-chain-analytics-stack/) |
| [Market analysis](examples/market-analysis/) | What happened in a market, what comes next, and what does a disclosure rule require? | 6 questions: data profile, leaders and news, unusual sessions, who moves together, five-session outlook, SEC Form 8-K Item 1.05 | Auto Ontology text-to-SQL · cuDF, cuML, nx-cugraph (no code change) · Kumo · Nemotron embed and rerank | [market-analysis](evals/market-analysis/) |
| [Provider billing integrity](examples/provider-billing-integrity/) | Which providers should be referred for investigation, who is tied to them, and what policy supports acting? | 22 questions: related-entity cluster, top-level billing, decoys, Kumo audit risk against a rule baseline, 42 CFR policy, referral | Kumo · cuDF, cuGraph (nx-cugraph) · Nemotron embed and rerank · Auto Ontology | [provider-billing-integrity](evals/provider-billing-integrity/) |
| [Cyber exposure triage](examples/cyber-exposure-triage/) | Of an agency's open scanner findings, which assets must be remediated now, which can wait, which are false positives, and is anything already being exploited? | 19 questions: KEV exposure, affected builds, internet reachability and chokepoint, mitigations, BOD 26-04 Table 1 deadlines per host, exploit attempts, one intrusion's timeline and blast radius, urgent set with a five-check proposal | Nemotron embed and rerank · Auto Ontology · cuDF (cudf.pandas), nx-cugraph · Nemotron 3.5 Super VL vs a frontier model as the agent · OpenShell sandbox per arm, NeMo Relay traces | [cyber-exposure-triage](evals/cyber-exposure-triage/) |

Each example switches a component (retrieval, Auto Ontology, GPU) off and on between runs, so the same folder is the
demo and the eval. Data is synthetic; the rule and policy texts are public domain. Results are proposals for human
review: no approvals, bookings, releases or findings of fraud.

## Value shown so far

What each component adds, measured as the component off against on with the same model and data. **Accuracy**: right
answers and sound decisions. **Efficiency**: the agent's time, tokens and cost to get there. **Performance**: how fast
the analysis runs. Status: **shown**, **suggestive** (right direction, too few runs), **not shown** (no clear
difference), **worse**, or **not run yet**. Details, sample sizes and evidence: [evals/RESULTS.md](evals/RESULTS.md);
the plan for what's missing: [evals/PLAN.md](evals/PLAN.md).

| Component | Value | Supply-chain allocation | Market analysis | Provider billing integrity | Cyber exposure triage |
| --- | --- | --- | --- | --- | --- |
| **Nemotron retrieval** (embed, parse, rerank) | Accuracy | **Shown** without documents: 0/21 → 21/21. **Not shown** for a coding agent that searches 8,012 documents itself: 0.96 vs 0.94 ([study](evals/supply-chain-analytics-stack/evidence/study-sc-retrieval-2026-11-13/)) | **Suggestive**: 9/11 → 11/11 | **Suggestive**: 0.62 → 1.00 | Not shown at one run each: Nemotron retrieval 12/15, the agent's own grep 13/15, no documents 12/14 with one urgent asset missed; the judged rubric tasks pass 4/4, 4/4 and 2/3 ([arm pilot](evals/cyber-exposure-triage/evidence/fa-03/)) |
| | Efficiency | **Worse**: 32% slower, same tokens and cost ([study](evals/supply-chain-analytics-stack/evidence/study-sc-retrieval-2026-11-13/)) | Not run yet | Not run yet | Not proven: 22 min and 8.0M tokens with Nemotron retrieval, 31 min and 9.4M with grep, 26 min and 6.1M without documents (one run each) |
| | Performance | Not run yet | Not run yet | Not run yet | Not run yet |
| **Auto Ontology** | Accuracy | **Suggestive** with the definitions only in Auto Ontology: 16/16 vs 13/16 on ERP-style data, all misses internal transfers counted as demand ([one run each](evals/supply-chain-analytics-stack/evidence/study-sc-ontology-erp-2026-11-14/)), and 16/16 vs 15/16 on the standard data ([one run each](evals/supply-chain-analytics-stack/evidence/study-sc-ontology-nosop-2026-11-14/)); no difference when the definitions are also in a document; +0.07 in controlled questions; **suggestive** against schema-only SQL (25/27 vs 21/27) | Definitions **shown** (1/7 → 7/7 as text); Auto Ontology **not shown** (1/7; 3/7 with definitions) | **Worse**: 4/6 vs 6/6 for schema-only SQL | Not shown with an agent: 12/15 with Auto Ontology and 12/15 with schema-only SQL, both answering the two graded ontology questions and passing all four judged rubric tasks ([arm pilot](evals/cyber-exposure-triage/evidence/fa-03/)); Auto Ontology alone: 0/2 compiled from the data, 2/2 with the SOP definitions loaded (one run each) |
| | Efficiency | Mixed: with the definitions also in a document, 3.5M tokens vs 4.4–6.2M ([one run](evals/supply-chain-analytics-stack/evidence/study-sc-ontology-agent-2026-11-14/)); with them only in Auto Ontology, 40–60% slower and 1.5–2× the tokens ([one run each](evals/supply-chain-analytics-stack/evidence/study-sc-ontology-erp-2026-11-14/)) | Not proven: 32–553 s per question | Not proven: one run hung for an hour | Not proven: the ontology run took 44 min and 9.4M tokens against 22 min and 8.0M for the base (one run each) |
| | Performance | Not run yet | Not run yet | Not run yet | Not run yet |
| **Kumo** | Accuracy | Not run yet | Not proven: runs live, 12 issuers | Not proven: ranks the ring first, as does the rule baseline (11 labels) | Not used |
| | Efficiency | Not run yet | Not run yet | Not run yet | Not used |
| | Performance | Not run yet | Not proven: about 4 s per call | Not proven: about 2 s per call | Not used |
| **CUDA-X** (cuDF, cuML, cuGraph, cuOpt) | Accuracy (same results on GPU) | Not run yet | **Shown**: results agree at every scale | **Shown**: scores and clusters match | **Shown**: the same exploit-attempt assets, reachable high-value assets, chokepoint and aggregates on GPU ([benchmark](evals/cyber-exposure-triage/evidence/gpu-benchmark-large-7.json)) |
| | Efficiency (decisions within a time budget) | Not run yet | Not run yet | Not run yet | Not shown: the GPU agent run (cuDF on the L40S) reached 13/15 but hit the 60-minute budget where the CPU run finished in 22 min at 12/15 ([arm pilot](evals/cyber-exposure-triage/evidence/fa-03/), one run each) |
| | Performance | Not run yet (CPU pass at the large preset: ~10.6 s) | **Shown**: 5.9–13.5× at 50k issuers; slower at 36 | **Shown**: 1.8–4.1× at 100k providers; slower at 1k | **Shown**: 8.8× at the large preset (226 s to 26 s on an L40S), 2.7× at medium; slower at small (0.3×) ([benchmark](evals/cyber-exposure-triage/evidence/gpu-benchmark-large-7.json)) |

## Run an example

> **NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Start with the example's README: it has the quickstart, the prompt and the runtimes it can use. Python 3.12 runs
every example on CPU; an NVIDIA API key adds Kumo and Nemotron, an Auto Ontology deployment adds the ontology, and a
GPU with RAPIDS and cuOpt adds the accelerated paths. Install the agent skills where your harness finds them:
`python3 scripts/install_skills.py --global`, or into a run with `python3 scripts/install_skills.py RUN/.agents/skills`
(each example's quickstart does this).

Each example runs in two modes:

- **Demo:** run the agent on the example and read its answers, receipts and proposal.
- **Eval mode:** score the run with the example's eval kit in `evals/`, or compare runs with one component switched
  off. The kit holds the reference answers, so each quickstart prepares the run in its own directory outside this
  repository, where the agent works without them.

## Layout

| Folder | Contents |
| --- | --- |
| `examples/<name>/` | What the agent sees: prompt, data or data generator, runtimes, utilities |
| `evals/<name>/` | Scoring, reference answers, studies and recorded runs; kept away from the agent |
| `.agents/skills/`, `skills.lock.json`, `scripts/install_skills.py` | Agent skills from the libraries' own repositories (cuDF, cuML, cuOpt, Auto Ontology; Kumo and cuGraph maintained here), where harnesses find them; `install_skills.py RUN/.agents/skills` or `--global` installs them, `--refresh` updates them from each library's main |
| `evals/studies/`, `evals/shared/` | Study specs written before the runs, and the shared tools: `uplift_stats.py` (verdicts), `trace_metrics.py` (efficiency), `benchmark_rows.py` |
| `tests/` | Offline tests for all four examples: `pip install -r requirements-dev.txt && python3.12 -m pytest tests` |

See the [dependency license manifest](DEPENDENCIES.md) for package licenses and source references.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party attributions and the
[`licenses/` directory](licenses/) for bundled license texts. The adapted `market_analytics`
component includes its own [LICENSE](evals/market-analysis/gpu/market_analytics/LICENSE)
and [NOTICE](evals/market-analysis/gpu/market_analytics/NOTICE).

## Provenance

Copied from an internal NVIDIA research repository (`agentic-analytics-experiments`, not publicly accessible):
supply-chain allocation and market analysis at commit `568185e` (main), provider billing integrity at `8db8694`
(PR #17). Changes in this copy: files that stayed behind are not linked, four study scripts take paths from the environment instead
of a local machine, and archived skills are left out. The cuDF, cuML and cuGraph skills are snapshots of upstream
skill proposals that were not merged upstream; the cuOpt and ontology skills come from merged upstream sources.
