# Evidence and scope

## Current CPU-client access proofs

[`cpu-access-review.json`](cpu-access-review.json) records native Kumo prediction,
hosted parsing/reranking and a native Gym verifier check, all through per-run
scripts without our own GPU. These are narrow integration proofs, not full
workflow/retrieval quality, Gym-managed rollouts, memory benchmarking or training.

## Prompt-first six-question run

[`prompt-first-run-1/`](prompt-first-run-1/) is a full run of the current runbook in
the existing Pi harness: the actor's answers, its per-run scripts and outputs, 21/21
independent checks and a separate-judge pass. Hosted Kumo/Retriever ran from CPU
clients; GPU libraries were replaced by labeled CPU controls. One synthetic run.

## Native Gym rollouts and native Auto-Ontology

[`gym-supply-decision.json`](gym-supply-decision.json): three native NeMo Gym 0.7.0
runs of the memory-transfer questions under context options (Gym `simple_agent`,
our verifier from [`../gym/`](../gym/), Opus 4.8, n=3). Compact per-rollout rows; raw
rollouts stayed local. Single-shot, not the six-question workflow or training.

[`native-ontology-sql/`](native-ontology-sql/): native Auto-Ontology 1.1.0 ingest,
compile and text-to-SQL on the example data vs a schema-only control. Includes the
per-run scripts (`make_db.py`, `compare.py`), the ingested descriptions/analyses and
evaluator-only gold SQL. Ran in-process with the same agent payload as
`ontology-sql-eval`'s Gym arm, not through Gym. n=3; directional.

## Cross-model, six-question, CPU-analog and training-prep evidence

- [`gym-supply-decision.json`](gym-supply-decision.json) `cross_model_n10`: four models,
  n=10, health (provider content-filter stops) kept apart from reward.
- [`gym-analysis-questions.json`](gym-analysis-questions.json): six questions as Gym rows;
  v1 re-scored with native `gym eval reverify`, v2 with the Q3 frame stated.
- [`prompt-first-run-2-cpu-analogs/`](prompt-first-run-2-cpu-analogs/): full run with CPU
  analogs and GPU rerun commands; none of the GPU commands has run yet.
- [`training-prep.json`](training-prep.json): native `gym eval profile` per task; no training run.
- `native-ontology-sql/results.json` `curation_v2`: curation fix, re-measure and held-out questions.

## Re-scoring recorded runs

Each run folder holds `PROMPT.md`, `RUNTIMES.md`, `answers/`, `scripts/` and `outputs/`, so any run can
be re-scored: `python3.12 ../evaluate_run.py prompt-first-run-N <out> --no-judge`. The checker adds
requirements over time (CPU-control labels, saved solver arrays), so run 1 now scores 27/29 under v3
(21/21 under its own checker). `outputs/` for runs 1–4 were added late: a local Git exclude had kept
them out of earlier commits.

## Run 5: quickstart, clean pass

[`prompt-first-run-5-quickstart/`](prompt-first-run-5-quickstart/): the quickstart after run 4's fixes; 28/28
checks and a judge pass. Includes a host-trace summary.

## Run 4: quickstart validation

[`prompt-first-run-4-quickstart/`](prompt-first-run-4-quickstart/): the example README followed as written from
`main`; quickstart fixes recorded there. The canonical checker is [`../check_run.py`](../check_run.py).

## Run 3 and Gym v3

- [`prompt-first-run-3-full-stack/`](prompt-first-run-3-full-stack/): full run on the current
  stack; `check_run.py` v3 (also passes run 2).
- [`gym-v3.json`](gym-v3.json): correct/decided per cell, with provider stops counted separately.
  [`training-prep.json`](training-prep.json) is refreshed from v3 profiles.

## Historical prototype

The remaining files are recordings from the retired custom-harness prototype, not execution or
quality evidence for the current prompt-first runbook. The original code is at
[`bab7da4`](https://github.com/NVIDIA-dev/agentic-analytics-experiments/tree/bab7da4/examples/analytics-stack-mvp).

- `accepted-decision-workflow.md`: earlier model-authored synthetic decision.
- `decision-workflow-review.json`: rejected/incomplete/accepted development probes.
- `stock-qa-review.json`: narrower Q&A review seeds from an earlier revision.
- The original standalone report remains in Git history at
  [`accepted-decision-workflow.html`](https://github.com/NVIDIA-dev/agentic-analytics-experiments/blob/bab7da4/examples/analytics-stack-mvp/evidence/accepted-decision-workflow.html).

Prompts, models and code changed between probes; no benchmark/generalization,
full-native-stack or training claim follows. Withhold these answers/verdicts from
actors during evaluation. Use the current [plan](../docs/PLAN.md) and a fresh run.
