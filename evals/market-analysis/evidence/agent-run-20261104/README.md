# Recorded agent run, 2026-11-04

One model-driven run of the example's current RUNBOOK, with the default settings (36 issuers, the three rule texts,
Nemotron retrieval, Auto Ontology on, GPU auto, Kumo on), then scored with the kit.

- **Agent:** a Claude Code subagent (a Claude model) given only the run directory `prepare_run.py` made, with
  `NVIDIA_API_KEY` and an Auto Ontology token file in its environment, a Python 3.12 environment with RAPIDS 26.06 and
  kumo-relational-client 1.0.2, and the instruction to work only inside the run directory. Its prompt was "follow RUNBOOK.md".
- **Host:** one H100 NVL; Auto Ontology on Docker Compose on the same machine.
- **Evaluation:** `python3 evals/market-analysis/evaluate_run.py RUN_DIR OUT --judge nvidia/nemotron-3-ultra-550b-a55b
  --result RUN_DIR/final-message.md`.

| Path | Contents |
|---|---|
| `run/settings.json`, `run/answers/`, `run/receipts/`, `run/scripts/`, `run/outputs/` | What the agent wrote (the embedding cache is left out) |
| `run/final-message.md` | The agent's report (local paths replaced by `RUN_DIR`) |
| `superseded-q5/` | The first Question 5 answer and receipt, from the old Kumo query the run flagged |
| `eval/checks.json`, `eval/episode.json`, `eval/evaluation.json`, `eval/summary.json` | The kit's checks, the judge's episode and verdict, the summary |

**Result:** passed. 67/67 checks; Question 3 has 7 of the 12 planted shocks in its top 10; the judge passed all six criteria
with no issues. Nothing was blocked. The run flagged that Question 5's Kumo query did not ask about the five sessions after
the anchor; after the fix the same agent re-answered Question 5 and the run was re-scored with the same result. The files
here are the re-scored run. See [STATUS.md](../../STATUS.md).
