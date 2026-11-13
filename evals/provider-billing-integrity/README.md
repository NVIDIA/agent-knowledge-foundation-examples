# Eval kit for the provider billing integrity example

Measures what the [example](../../examples/provider-billing-integrity/README.md) can show: whether a run's answers are right, and what
**retrieval**, **ontology** and **GPU acceleration** add. The example runs without this kit and the agent never sees it. Data is
synthetic (the policy text is real); results are directional, with 22 tasks, 14 of them tagged to a capability.

| Measure | Files | How it works |
|---|---|---|
| Run quality | [`grade.py`](grade.py), [`judge_prompt.md`](judge_prompt.md) | Grades `answers/<id>.json` against the reference answers in this kit's [`tasks.json`](tasks.json) (22 tasks with reference answers and rubrics; format in [`../../examples/README.md`](../../README.md)). Set, exact and numeric tasks are checked in code; rubric tasks go to `judge-episodes.json` for any model judge using the prompt. Blocked answers are counted apart from accuracy |
| Retrieval, ontology | [`arms.json`](arms.json), [`compare.py`](compare.py) | One run of [`PROMPT.md`](../../examples/provider-billing-integrity/PROMPT.md) per arm (retrieval `none`/`bm25`/`nemotron`; ontology `schema`/`auto_ontology`), recorded in `answers/run.json`; `compare.py` tabulates accuracy per arm on the tasks whose `measures` name the capability |
| GPU | [`gpu_benchmark.py`](gpu_benchmark.py) | The example's CPU and GPU tools on 1,000, 10,000 and 100,000 scaled providers (warm, in-process) with a result-equality check |

```bash
python3 evals/provider-billing-integrity/grade.py RUN_DIR OUT_DIR [--judgments FILE]
python3 evals/provider-billing-integrity/compare.py OUT_A OUT_B ...
python3 evals/provider-billing-integrity/gpu_benchmark.py --providers 10000 100000 --output receipt.json   # GPU environment
```

The harness is yours: any agent that can run the example's commands and write the answer files works. Tag each run with its arms, grade
it, and give `compare.py` several graded runs (repeat each arm; one run per arm is an anecdote).

## What is and is not measured

- **GPU:** [`evidence/gpu-benchmark.json`](evidence/gpu-benchmark.json), one H100 NVL, cuDF 26.06: the GPU is slower at 1,000 providers
  (0.47x scan, 0.83x related), faster at 10,000 (1.7x, 1.5x) and 100,000 (4.1x, 1.8x), and every score and cluster matched. Task
  answers are identical on both paths, so GPU arms in `compare.py` show only that answers still agree; speed comes from the benchmark.
- **The tagged tasks are qualified.** Four retrieval tasks (`policy-*`) have exact numeric gold quoted from the four 42 CFR sections;
  three ontology tasks (visit share for P037, the 90-day finding count, the cluster total) need a definition the schema does not state,
  each with a named shortcut that gives a different number (checked in `tests/test_provider_billing_integrity.py`). The four-section
  corpus is small enough to read whole, so the `none` arm tests memory against the text, not retrieval at scale.
- **Arm comparison, run 2026-11-05** ([evidence](evidence/arm-comparison.json)): one Claude subagent per run, two repeats per arm,
  on the deterministic tasks only (4 retrieval, 3 ontology; the rubric tasks were not run, which is the `unjudged` column below). Auto
  Ontology was compiled from the data alone, with no definitions added.

  | Capability | Arm | Runs | Pass / fail / blocked | Accuracy |
  |---|---|---|---|---|
  | Retrieval | none (memory) | 2 | 5 / 3 / 0 | 0.62 |
  | | bm25 | 2 | 8 / 0 / 0 | 1.00 |
  | | nemotron embed + rerank | 2 | 8 / 0 / 0 | 1.00 |
  | Ontology | schema (SQL from schema and values) | 2 | 6 / 0 / 0 | 1.00 |
  | | auto_ontology | 3 | 4 / 2 / 3 | 0.67 of graded |

  - **Retrieval beats memory, but BM25 ties Nemotron.** Memory got the retention period, the notice delay and the revocation timing wrong
    in different runs (a 180-day delay, a 2-day referral, a 60-day effective date). With four short sections, keyword search is enough, so
    this corpus cannot show embed and rerank adding anything over BM25.
  - **Auto Ontology did worse than plain schema SQL here.** Both schema runs inferred "visits" as the office-visit codes and got P037's
    share right (0.0714); both completed Auto Ontology runs, and the earlier live receipt, used all claims or a share of total claims
    (0.027, 0.0079, 0.027) and failed. It matched on the cluster total and the 90-day finding count in both runs. Run 1 was blocked on all
    three: the first request produced no receipt and the agent stopped it (the instance was logging 400s from the non-reasoning model);
    the blocked runs are reported apart from accuracy. This does not show that an ontology cannot help: no definitions were supplied, and
    the unmodified compiled layer did not know the visit-share rule. The test that would show it (the same arm with the definition added as
    a term description) was not run.
  - **Caveats.** Runs are Claude subagents, so `none` measures Claude's memory of 42 CFR; what an agent may read is an instruction, not a
    sandbox; two repeats and 3 to 4 tasks per arm give directional evidence at best.
