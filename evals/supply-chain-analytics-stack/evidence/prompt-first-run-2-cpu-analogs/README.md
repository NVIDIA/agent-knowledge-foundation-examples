# Prompt-first six-question run 2: CPU analogs, GPU-ready scripts

Actor: `azure/anthropic/claude-opus-5-5` in the existing Pi harness (read/bash/write/edit),
fresh directory with only `scenario.json`, `PROMPT.md` (same as run 1), `RUNTIMES.md`
and verified skill snapshots. The only change from run 1 is `RUNTIMES.md`, which names
the CPU analogs and asks for scripts that run unchanged on a GPU machine.

- **CPU analogs, labeled in every output:** pandas (cuDF), NetworkX (cuGraph),
  scikit-learn (cuML), SciPy HiGHS MILP (cuOpt). Every solver stage's arrays are
  saved in `outputs/formulations/` for cuOpt. `scripts/README.md` lists the GPU rerun
  command for each step (`cudf.pandas`, nx-cugraph, `cuml.accel`, cuOpt arrays).
  **None of these GPU commands has run yet.**
- **Native calls (CPU clients):** hosted Kumo (two HTTP 200 calls, request IDs
  recorded) and hosted NeMo Retriever reranking.
- **Decision:** baseline candidate north 4 / south 6 / west 2, total firm-order gap 5
  (the minimum; today's 4/4/4 gives 6). It is the same under every forecast method,
  and it stays PROPOSED_FOR_REVIEW. Kumo was worse than naive on the single
  backtest fold, and the actor reported that.
- **Evaluation:**
  - 27/27 independent checks (`independent-checks.json`, from the evaluator-only
    `check_run.py`, v2: receipts found by content, CPU-analog labels and saved
    formulation checked).
  - The Gym `analysis_questions` verifier also passes Q5/Q6, including optimality.
  - A separate judge (`nvidia/nvidia/nemotron-3-ultra`) passed (`evaluation.json`).

One synthetic run: not a benchmark, accuracy, GPU-execution or production claim.
Withhold from evaluated actors.
