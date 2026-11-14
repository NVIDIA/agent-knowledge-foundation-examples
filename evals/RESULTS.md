# Results so far, and what still needs to run

Each row is one comparison: the component off against on, same model and data. *n* counts scored units (question ×
seed, or task runs). *Shown* means the difference is clear at that *n*; *suggestive* means right direction, too few
units; *not shown* means no clear difference; *worse* means a clear difference the wrong way. The plan for running what's missing, at a scale where each
component should matter, is in [PLAN.md](PLAN.md). The summary is in the [README](../README.md#value-shown-so-far).

| Component | Example: what ran | Result | n | Status | Still to run |
| --- | --- | --- | --- | --- | --- |
| Retrieval: accuracy | Supply chain: controlled QA, 1,212 documents, 3 seeds | No documents 0/21 · BM25 18/21 · Nemotron 21/21 (only Nemotron finds the priority-customer amendments) | 21 | Shown vs none; vs BM25 on one question type | – |
| | Supply chain: [agent study](supply-chain-analytics-stack/evidence/study-sc-retrieval-2026-11-13/), large preset (8,012 documents), 5 seeds × 3 repeats | Python only 0.96 · + Nemotron 0.94 (−0.025, CI −0.05 to 0); every q6 decision sound in both arms; the only misses are one question both arms read narrowly | 80 | Not shown: the interval rules out a gain here | Notices only as images (`--render-scans`); questions phrased away from the documents |
| | Market: controlled QA, 1,608 SEC rule documents | No documents 9/11 · BM25 11/11 · Nemotron 11/11 | 11 | Suggestive vs none; BM25 = Nemotron | Paraphrased questions; agent pairs |
| | Provider billing: agents, 4 policy sections | No documents 0.62 · BM25 1.00 · Nemotron 1.00 | 8 | Suggestive vs none; BM25 = Nemotron | A full 42 CFR corpus; more repeats |
| Retrieval: efficiency | Supply chain: [agent study](supply-chain-analytics-stack/evidence/study-sc-retrieval-2026-11-13/) | Wall clock 15.4 vs 21.1 min per run (ratio 1.32, CI 1.10 to 1.67); tokens 4.7M vs 4.3M (not shown); cost $2.25 vs $2.24 | 15 runs per arm | Worse: retrieval is slower | As above |
| Ontology: accuracy | Supply chain: controlled QA, opaque codes, 3 seeds | Value profile 28/30 · definitions as text 29/29 · Auto Ontology 30/30 (+0.07, CI 0 to 0.17) | 30 | Not shown | [supply-chain-ontology](studies/supply-chain-ontology.json): 80 rule-dependent units (needs Auto Ontology) |
| | Supply chain: Auto Ontology vs schema-only SQL, 9 questions × 3 | 25/27 vs 21/27 (schema-only misses the spare-parts rule); 17/27 vs 19/27 without retries (provider stops) | 27 | Suggestive | Rule-dependent questions at scale |
| | Market: 7 definition-dependent questions | Schema + value profile 1/7 · definitions as text 7/7 (+0.86, CI 0.57 to 1.00; written for these questions) · Auto Ontology compiled 1/7, with definitions 3/7 (no SQL in 7/21 runs) | 7 | Definitions shown; Auto Ontology not | Auto Ontology with definitions loaded, repeated |
| | Provider billing: agents, 3 questions | Schema-only 6/6 · Auto Ontology 4/6 plus one blocked run | 6 | Not shown (worse) | Definitions loaded; more questions |
| Ontology: efficiency | Market, provider billing | Auto Ontology 32–553 s per question; one run hung for an hour | – | Negative today | Latency, SQL attempts, turns, tokens |
| GPU: runtime | Market: fixed workload, H100 | 36 issuers 0.1–0.4× · 10k issuers 1.4–9.6× · 50k issuers 5.9–13.5×; results agree | 5 repeats | Shown at scale | [market-gpu-runtime](studies/market-gpu-runtime.json): 3 datasets × 5 repeats (needs a GPU host) |
| | Provider billing: fixed workload, H100 | 1k providers 0.5–0.8× · 10k 1.5–1.7× · 100k 1.8–4.1×; results agree | 1 per size | Shown at scale | [provider-billing-gpu-runtime](studies/provider-billing-gpu-runtime.json): 1M providers, 5 runs (needs a GPU host) |
| | Supply chain | Never on a GPU; cuOpt never called. [CPU sizing at the large preset](supply-chain-analytics-stack/evidence/gpu-benchmark-cpu-sizing-large.json) (laptop): a warm pass takes ~10.6 s (forecast over 300k series 8.6 s; allocation LP with 134k variables 1.8 s) | – | Not run | [supply-chain-gpu-runtime](studies/supply-chain-gpu-runtime.json): benchmark built, CPU side validated (needs a GPU host); cuOpt not built |
| GPU: decisions | All | Not measured | – | Not run | Decision quality within a fixed planning window |
| Kumo | Market, provider billing | Runs live; provider billing ranks the ring first, as does the rule baseline (11 findings) | 11–12 labels | Not shown | Backtests with hundreds of labels |

