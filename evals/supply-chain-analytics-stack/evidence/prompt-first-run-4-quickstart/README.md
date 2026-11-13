# Run 4: quickstart validation from `main`

The example's README quickstart, followed as written in a clean checkout of `main` (`62704bf`).
`RUNTIMES.md` kept CPU analogs, embed/rerank, Kumo and Auto-Ontology; GPU and parse were removed
(no GPU, no document images). Actor: Pi with `aws/anthropic/bedrock-claude-opus-5-5`, after the
Azure route was rate-limited (429) in an earlier attempt.

Quickstart fixes found and made during this run:
- **Install:** `pip install` fails on externally managed Pythons, so the README now creates a venv.
- **CPU guidance:** the GPU bullet carried the CPU-analog instructions, so deleting it removed
  them. `RUNTIMES.md` now has separate always-on CPU and optional GPU bullets.
- **Auto-Ontology API:** without a complete snippet, the agent grepped the whole Auto-Ontology
  installation for the API and stalled. `RUNTIMES.md` now has the complete snippet.
- **Labeling:** `RUNTIMES.md` now asks for outputs labeled "CPU control", matching `PROMPT.md`.

Result:
- **Decision:** baseline, north 4 / south 6 / west 2, total gap 5 (the lower bound). 18
  allocations tie on gap, and the tie-break policy is flagged for approval. Status PROPOSED_FOR_REVIEW.
- **Native and hosted:** Auto-Ontology text-to-SQL cross-check (rows matched the scenario) and
  Nemotron 3.5 rerank of the notes. Kumo was available but not used (judged unjustified for 9
  history rows). Everything else ran on CPU controls; MILP arrays are saved for cuOpt.
- **Checks:** 27/28 independent checks (`../../check_run.py`). Miss: two outputs had no backend label.
- **Judge:** the separate judge (`azure/openai/gpt-5.6-sol`) failed backend truthfulness on that
  labeling. It also flagged the "analog" wording, which the `RUNTIMES.md` fix above addresses.

Synthetic, one run; proposals only. Withhold from evaluated actors.
