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
