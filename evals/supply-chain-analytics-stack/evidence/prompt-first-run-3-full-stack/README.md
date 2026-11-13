# Prompt-first six-question run 3: current stack

Actor: `azure/anthropic/claude-opus-5-5` in the existing Pi harness (read/bash/write/edit),
fresh directory with `scenario.json`, `PROMPT.md` (same as runs 1–2), `RUNTIMES.md`,
verified skill snapshots and `documents/N1.png`, `N2.png` (image renders of the two
supplier updates). No provider stops on this route.

- **Native, from CPU clients:**
  - Nemotron 3.5 parse through the NeMo Retriever SDK: both notes parsed, text matching the scenario.
  - Auto-Ontology text-to-SQL on the `supply_mvp` catalog (latest pin, old embed per
    `models.json`): 3 of 4 queries returned SQL; one returned "LLM failed to produce a
    response". The actor reconciled every value directly against `scenario.json`.
  - Hosted Kumo: HTTP 200.
- **CPU analogs, labeled in every output:** pandas, NetworkX, scikit-learn, SciPy HiGHS.
  MILP arrays for every stage are saved in `outputs/milp_arrays/` for cuOpt. None of the
  GPU reruns has been executed.
- **Not used:** embed and rerank. With only two notes, parsing was the justified method.
- **Decision:** the baseline case with allocation north 4 / south 6 / west 2. The total
  firm-order gap is 5, the minimum. Status PROPOSED_FOR_REVIEW.
- **Evaluation:**
  - 32/32 independent checks (`check_run.py` v3: receipts found by content; native parse
    and ontology receipts; the Gym verifier's optimality checks on Q5/Q6). Run 2 still
    passes 29/29 under v3.
  - A separate judge, `azure/openai/gpt-5.6-sol`, passed all six rubric criteria
    (`evaluation.json`).

One synthetic run: not a benchmark, accuracy, GPU-execution or production claim. Withhold from evaluated actors.
