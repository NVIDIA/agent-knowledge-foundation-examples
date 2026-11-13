# Two-turn protocol: smoke run

One agent run of the eval-mode protocol as the [example README](../../../../../examples/supply-chain-analytics-stack/README.md#demo-and-eval-mode)
now writes it, to check the protocol end to end rather than to measure a component. Pi with Opus 5.5
(`nv-inference-hub`, `azure/anthropic/claude-opus-5-5`), on CPU, Python only (NVIDIA model variables unset; the
GPU, NVIDIA model, Kumo and Auto-Ontology lines deleted). Data: `generate_data.py --preset small --codes opaque --seed 7`.
On this seed the contract amendments add priority-one need, so the priority check is exercised.

| Turn | Prompt | Wall clock | Tool calls |
| --- | --- | --- | --- |
| 1: analysis | `PROMPT-enterprise.md` (no checkpoints) | ~15.5 min | 61 |
| 2: checkpoints | `PROMPT-checkpoints.md`, same session (`pi --continue`), after `chmod a-w answers/q*` | ~1 min | 5 |

[`score_run.py`](../../../enterprise/score_run.py) on this folder ([`scores.json`](scores.json)):

| Check | Result |
| --- | --- |
| Ontology checkpoints | 10/10 |
| Retrieval checkpoints | 6/7: C09 listed the three customers promoted by amendment but not the three tier-P1 customers |
| q6: hub × family cells hit by the cut, within what arrives | 4/4 |
| q6: correction shown (allocation above the notice alone at the corrected hub) | 0/2: the run allocated 66% of arriving units and held the rest back, so the allocation cannot show it; `q6.md` states it used R1, and its 17,237 arriving units match the corrected total |
| q6: units beyond arrivals and valid quotes | 0 |
| q6: priority-one firm need filled (of what its own units could fill) | 100% |
| Seconds (`timed.py`, 13 script runs including reruns; last run per script) | 9.2 s, no GPU, no hosted models |

What the run confirms:
- **Turn 1 never saw the checkpoints**, and turn 2 left the turn-1 answers byte-identical (checksums before and after).
- **The agent ran every script through `timed.py`**, including reruns, so the scorer read only `outputs/timings.jsonl`.
- **The allocation file used the pinned columns** (`site_id,item_id,units`), so the priority check could run.
- **Checkpoints and decision checks measure different things.** The checkpoint missed the tier-P1 customers, but the
  decision filled all priority-one need (here the tier-P1 customers' due orders are covered by stock).
- **One false positive found and fixed:** the scorer first marked the corrected-hub cells as "notice only". An
  allocation at or below the notice may just hold units back, so it now reports the correction as shown or not, not
  as a failure.

Kept: `RUNTIMES.md`, `answers/`, `scripts/`, the JSON outputs, `timings.jsonl`, the allocation CSV, the truth for
this seed, and the checkpoint questions as asked. Not kept: the other CSV and array outputs and the host traces.
Re-score offline from the repository root:
`python3.12 evals/supply-chain-analytics-stack/enterprise/score_run.py evals/supply-chain-analytics-stack/evidence/eval-mode/two-turn-smoke evals/supply-chain-analytics-stack/evidence/eval-mode/two-turn-smoke/run`.
