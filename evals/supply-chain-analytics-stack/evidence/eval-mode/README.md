# Eval mode: one switch, two agent runs

The example's [eval mode](../../../../examples/supply-chain-analytics-stack/README.md#demo-and-eval-mode) on enterprise data.
Both runs used the same prompt (`PROMPT-enterprise.md`), data, skills and agent: Pi with Opus 5.5 via Bedrock
(`aws/anthropic/bedrock-claude-opus-5-5`), on CPU. They differ only in `RUNTIMES.md`:

| Run | Runtimes | Ontology checkpoints | Retrieval checkpoints | Shortcuts | Wall clock | Tool calls |
| --- | --- | --- | --- | --- | --- | --- |
| [`arm-a-python`](arm-a-python/) | Python only (NVIDIA model keys removed from the environment) | 10/10 | 7/7 | 0 | 17 min | 62 |
| [`arm-b-retrieval`](arm-b-retrieval/) | + Nemotron embed and rerank | 10/10 | 7/7 | 0 | 22 min | 67 |

Data: `generate_data.py --preset medium --codes opaque --seed 7` (120 sites, ~0.5M rows, 1,212 documents).

**Result: no difference at this scale for this agent.** Without the Embed and Rerank lines, the agent searched the
1,212 documents with its own scripts and found every key fact: the cut, its correction, priority customers and valid
quotes. With them, it embedded the corpus and reranked passages, which added about 112 s and gave the same answers. The
ontology checkpoints were all right in both runs: the definitions are also in an SOP among the documents, and the
agent read it.

This matches the [controlled studies](../../enterprise/README.md), with one difference. There, a model given *no*
documents scored 0/21; a coding agent that can search the corpus itself is a much stronger baseline. Settings where the
switch should matter: `--preset large` (~8,000 documents), `--render-scans` (notices only as images, for parse), or a
smaller model. One run per setting is a demonstration, not a measurement; repeat runs before drawing conclusions.

**These runs saw the checkpoints during the analysis.** The prompt pointed to `data/checkpoints.json`, whose
questions name what to look up ("Which customers are priority-one accounts on 2026-11-02?"). A coding agent can grep
1,212 documents for exactly that, which may be part of why both arms scored 17/17. The example now asks the
checkpoints in a second turn, after `q6` is written, and `score_run.py` also checks whether the decision used the facts:

| Decision check (`answers/q6.json`) | Arm A | Arm B |
| --- | --- | --- |
| Hub × family cells hit by the cut, allocated within what arrives | 10/10 | 10/10 |
| Correction shown: allocation above what the notice alone allows at HUB-NW-05, where the correction raised supply | 2/2 | 2/2 |
| Units beyond arrivals plus valid quotes (the sensor quote had expired) | 0 | 0 |
| Priority-one firm need filled first | not scorable: allocation CSV not kept | same |

Neither arm's `q6` used expedite. The priority check would not have separated the arms on this seed anyway: the three
customers promoted by amendment have their due orders covered by stock, so the amendments add no net need (on seeds
1–6 and 8 they add 6–127 units). `score_run.py` reports this as `amendments_change_need: false`. A [smoke run of the two-turn protocol](two-turn-smoke/)
on a seed where they do matter checks the new flow end to end.

**Off meant absent.** Arm A ran with the NVIDIA keys removed from the environment, not only with the Embed and Rerank
lines deleted, which is what makes the comparison sound (arm B's `runtime_receipt.json` shows the key configured). The
example now states it: switching a runtime off means removing its key or service as well as its line.

**Scoring note.** Scoring at first marked the valid-quotes checkpoint wrong in both runs. The agents had named the
quote documents ("DOC-00328: Expedite quotation for drive units") rather than the families, so the scorer now matches
names as whole words, one to one. The generator also now asks "which item families". These runs saw the earlier
wording ([`checkpoints-as-seen.json`](checkpoints-as-seen.json)).

**Seconds.** The first `scores.json` summed every `backend`/`seconds` record in `outputs/*.json` and overcounted
both runs:

- *Arm A: MILP 99 s.* Stage totals were counted along with their parts (`q5_solver_receipts.json` has 14.9 s plus six
  runs that add up to the same; q4's 1.58 s solve appears in two files). Counting only innermost records still gives
  80 s, because each script uses one timer: the five q5 outputs record 6.2, 10.6, 14.9, 14.9 and 14.9 s, which are
  snapshots of one ~15 s run. Actual: 24 HiGHS solves took 11.9 s (0.02–1.2 s each), and the three MILP scripts ran
  16.7 s (q4 1.6, q5 14.9, q6 0.2). Re-running arm A's saved scripts with `timed.py` on the same data and library
  versions takes 24 s for the whole analysis ([`arm-a-rerun-timings.jsonl`](arm-a-rerun-timings.jsonl); outputs
  identical apart from times).
- *Arm B: retrieval counted twice.* `s01_doc_retrieval.py` wrote `doc_retrieval.json` and `doc_facts.json` with the
  same stage timer, so the 112 s of embed (87 s) and rerank (25 s) appear once under the NVIDIA backend and again under
  "python re (CPU) over full-scan". The full scan took about 0.05 s. "Added about 112 s" above is right; summing
  [`scores.json`](scores.json) by backend (~224 s) is not.

`scores.json` is re-scored with the current `score_run.py`, which counts each innermost record once and marks these
times unverified; use the figures above. New runs use `timed.py`, which writes one line per script to
`outputs/timings.jsonl`, so the scorer never reads times from agent JSON.

**GPU.** Every solve here is SciPy HiGHS as a CPU control for cuOpt; nothing called cuOpt. Arm A's MILPs (10,013–16,126
variables, 9,054–14,647 integer, 3,973–6,105 rows; `outputs/milp_*.npz`, regenerated by running `arm-a-python/scripts/`
on the preset and seed) are a better first cuOpt test than the quickstart's 11-variable models. At about 1 s per solve
on CPU, though, `--preset large` is where GPU time should show.

Re-score offline: `python3.12 evals/supply-chain-analytics-stack/enterprise/score_run.py evals/supply-chain-analytics-stack/evidence/eval-mode evals/supply-chain-analytics-stack/evidence/eval-mode/arm-a-python evals/supply-chain-analytics-stack/evidence/eval-mode/arm-b-retrieval`.
This folder keeps `RUNTIMES.md`, `answers/`, `scripts/` and the JSON outputs of each run. The CSV and array outputs
and the host traces are not kept; the data regenerates from the preset and seed. `truth/truth.json` now also holds the
decision truth (`decision`), from the current generator on the same preset and seed (same database and documents);
`validate_truth.py` recomputes it from the regenerated data.
