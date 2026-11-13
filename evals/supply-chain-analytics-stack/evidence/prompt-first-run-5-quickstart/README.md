# Run 5: quickstart validation after the run 4 fixes

Same procedure as run 4, from `main` (`1020e76`): the README quickstart as written, with GPU and
parse removed from `RUNTIMES.md`. Actor: Pi with `aws/anthropic/bedrock-claude-opus-5-5`; about
20 minutes, no provider stops.

- **Decision:** the same as run 4. Baseline north 4 / south 6 / west 2, total gap 5 (the lower
  bound); 18 allocations tie, and the tie-break policy is flagged for approval. Contingency 3/5/0;
  expedite 6/7/3 for a hypothetical USD 40. Status PROPOSED_FOR_REVIEW.
- **Native and hosted:** Auto-Ontology cross-check, Nemotron 3.5 rerank of the notes. Kumo was
  available but judged unjustified for 3 periods per site. Everything else ran on CPU controls,
  each output labeled; MILP arrays are saved for cuOpt (`*_arrays.json` / `.npz`).
- **Evaluation** (`../../evaluate_run.py ... --trace`):
  - 28/28 independent checks;
  - the separate judge (`azure/openai/gpt-5.6-sol`) passed all six criteria with no issues;
  - host trace: 24 tool calls, 1 failed, 19 skill files read (`host-trace-summary.json`).

Harness fixes made while evaluating this run:
- **Name independence:** the checker and episode builder no longer depend on output file names.
  This run used `s0N_` prefixes; earlier runs used `qN_`.
- **Nested receipts:** the episode keeps nested backend and solver receipts and lists the files
  written.
- **Host trace:** `--trace` summarizes skill reads and commands, the evidence the judge needs for
  method and skill use.

Synthetic, one run; proposals only. Withhold from evaluated actors.
