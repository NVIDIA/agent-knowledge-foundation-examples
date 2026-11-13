# Prompt-first six-question run 1

Actor: `azure/anthropic/claude-opus-5-5` in the existing Pi harness (read/bash/write/edit), fresh directory containing only `scenario.json`, `PROMPT.md`, `RUNTIMES.md` and verified skill snapshots. The actor chose its methods and wrote the per-run `scripts/`.

- Native calls: hosted Kumo (kumo-relational-client 1.0.2, two HTTP 200 predictions incl. a backtest) and hosted NeMo Retriever reranking, from CPU clients.
- CPU controls (labeled by the actor): no local GPU, so cuDF/cuGraph/cuML/cuOpt did not run; allocation used exact enumeration cross-checked with SciPy HiGHS.
- Kumo was worse than naive baselines on the single backtest point; the actor reported this and used forecasts only as a tie-break.
- Evaluation: 21/21 independent evaluator checks (`independent-checks.json`, evaluator-only script outside the actor workspace) and a separate judge (`nvidia/nvidia/nemotron-3-ultra`) passed all six rubric criteria (`evaluation.json`).

One synthetic run: not a benchmark, accuracy, GPU-execution or production claim. Withhold from evaluated actors.
