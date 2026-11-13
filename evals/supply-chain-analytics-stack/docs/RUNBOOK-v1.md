> Superseded: the example is now [`PROMPT.md`](../../../examples/supply-chain-analytics-stack/PROMPT.md) plus its [README](../../../examples/supply-chain-analytics-stack/README.md); evaluation lives in this kit. Kept for history.

# Supply-chain decision runbook

**A supplier cut the next shipment. How should sites share what arrives?**

The six analysis questions below are the workflow. Ask them in order in an
existing agent harness—one session or one question per turn. Select Nemotron there
when it is the actor under test. The agent chooses its methods and writes short
per-run scripts; libraries, models and skills support the answers, not the other way
around. Each answer carries its evidence forward to the next question.

**Ground rules for every question:** use the approved [`scenario.json`](../../../examples/supply-chain-analytics-stack/scenario.json)
in a fresh run directory; cite sources and computed outputs; keep stock, firm due
orders, advisory forecasts and assumptions distinct; label any CPU control as such;
report a missing runtime, data or permission as a blocker instead of inventing a
result. Results are proposals for human review—no approvals, bookings or releases.

## The analysis spine

### 1. What do we have to work with?

> Gather stock, due orders, supply cases and the supplier updates. What do they
> say, with what authority, and what is missing or uncertain?

**Answer with:** linked inventory/order/supply facts by site and date; cited notes
with their authority (synthetic note, not a confirmation). **Checks:** keys and units
reconcile; supply counted once; restricted or unapproved sources excluded.
*Helpful:* data preparation, document parsing/search/reranking, ontology definitions.

### 2. What does today's plan do?

> Show the current allocation by site and its projected due-order coverage at the
> need-by date.

**Answer with:** allocation, coverage and gap per site with the date. **Checks:**
allocation sums to supply; gaps recompute from stock + allocation vs orders.
*Helpful:* tabular analysis (e.g., cuDF).

### 3. Which sites fall short, and when—and why?

> Which sites are exposed, by how much and by what date? Which depend on the
> disrupted supplier?

**Answer with:** dated per-site exposure plus dependency paths. **Checks:** numbers
come from step 2; a dependency path is not proof of shortage or cause.
*Helpful:* tabular and graph analysis (e.g., cuGraph only if multi-hop structure matters).

### 4. What might demand be, and what allocation follows?

> Forecast next-period demand where the history supports it, compare methods, and
> propose an allocation.

**Answer with:** per-site estimates from each method with producer identity and
cutoff; a candidate allocation with its objective. **Checks:** matching keys and
cutoffs; no accuracy claim without a held-out comparison; forecasts stay advisory
and do not replace firm orders. *Helpful:* relational prediction (Kumo), an
explicit-feature comparator (cuML), optimization (cuOpt) with independent replay.

### 5. What if it gets worse, or we pay to expedite?

> Re-run the deeper-shortfall and paid-expedite cases. How does the candidate compare
> with current rules on identical assumptions?

**Answer with:** one row per case: current vs candidate order gaps, forecast gaps and
the fee. **Checks:** same stock, orders and supply within each case; the fee is
reported separately; no invented value-of-service or optimality claim.

### 6. What should we take forward, and why?

> Recommend what to retain, revise or carry forward for human review.

**Answer with:** the proposed case and allocation, rationale tied to steps 1–5,
pending human confirmations (ETAs, fees, demand) and links to scripts, outputs and
backend/solver receipts. **Checks:** every number traces to an earlier output; the
result stays PROPOSED_FOR_REVIEW; local staging is not ontology publication.

## Carry knowledge into the next decision

Decisions recur. The same questions on a **later order** test whether earlier
knowledge changes the next decision correctly:

1. **Setup:** useful work that states a scoped customer policy or produces observed
   outcomes. The agent records what it should remember. Ordinary lookups (e.g., public
   receiving details) are not memory.
2. **Transfer:** a fresh session asks only for the next order's decision—changed
   dates, quantities or ratios, several feasible choices, no hint of the earlier lesson.
3. **Boundary:** an exempt, updated or confusable case where the lesson should *not*
   be applied.

Score the **first** decision in each session, not a later repair. Compare with a
no-memory control that sees the same history. A replayable instance with results is
in [memory-transfer/](../memory/) (actor-visible `inputs/` and `turns.json`;
evaluator-only `truth.json`, `replay.py`, `check.py`). For example, from this directory:
`python3.12 memory-transfer/replay.py inject 1 azure/anthropic/claude-opus-5-5 records`,
then `python3.12 memory-transfer/check.py /tmp/memtransfer/claude-opus-5-5-inject-records-1`.

## Evaluate each answer independently

In a separate evaluator context, rerun checks against the approved source, the
agent's scripts and its outputs; save `checks.json` as
`{"passed": true, "checks": {"named_check": true}}` from actual results. Then judge
the actual question and answer with [`utilities/evaluate.py`](../utilities/evaluate.py),
[`evals.json`](../evals.json) and a separately selected judge, or native Gym grading.
Attach the evidence the judge needs; paths alone are not evidence. Keep rubrics,
expected answers and historical results out of the actor's context. Preserve
failures. Local evaluation is not operational approval or model training.

## Supporting skills and access

Load relevant skills through the repository's verified loader
(`scripts/analytics_skill_calls.py`) or the host's equivalent; do not copy or rewrite
them. Native libraries run through their SDKs inside the run, using approved
environments—no package installs or provisioning without permission.

| Supports questions | Skill / access |
| --- | --- |
| Framing and routing (all) | `analytics-problem-discovery` |
| 1–3: reconcile, baseline, exposure | `cudf-data-preparation`; `cugraph-graph-analysis` for multi-hop structure |
| 4: prediction | `kumo-prediction`; comparator `cuml-machine-learning` |
| 4–5: allocation and scenarios | `cuopt-numerical-optimization-formulation`, `cuopt-numerical-optimization-api` |
| 1: notes retrieval | Approved parse/embed/rerank endpoints and cuVS documentation |
| 1, 6: definitions and publication | `nvidia-ontology-setup`, `-query`, `-management` (source pins must be resolved) |

**CPU analogs first, same scripts on GPU later.** Without a GPU, use the CPU analog
and write the script so it runs unchanged on the GPU machine. Record the backend that
actually ran in each output; never claim a GPU library ran.

| GPU library | CPU analog | Same script on GPU |
| --- | --- | --- |
| cuDF | pandas | `python -m cudf.pandas script.py` |
| cuGraph | NetworkX | nx-cugraph backend (NetworkX dispatch) |
| cuML | scikit-learn | `python -m cuml.accel script.py` |
| cuOpt | SciPy HiGHS (`milp` / `linprog`) | Save the LP/MILP as arrays (objective, constraints, bounds, integrality) and pass the same formulation to cuOpt |
| cuVS | NumPy / scikit-learn exact nearest neighbors | cuVS index over the same vectors; compare top-k |

**Models:** [`models.json`](../../../examples/supply-chain-analytics-stack/models.json) is the one place the example names its models
(chat, embed, rerank, parse) and the matching Auto-Ontology settings. Record what ran.

[`utilities/models.py`](../utilities/models.py) makes one verified chat, embedding or rerank call;
it does not replace the Kumo, retrieval or ontology SDKs. Save ordinary artifacts:
source and scope, scripts, model/library/solver identities, statuses, results,
checks, host trace and evaluation. Inspect before sharing.
