# Shared problem-framing guidance

A required reference of analytics-problem-discovery, not an independently selectable skill.

Own **elicitation and the decision contract**, not catalog browsing, estimator selection, mathematical encoding, or solver execution. [Discovery](../analytics-problem-discovery/SKILL.md) owns routing and general elicitation; use [NVIDIA-STACK.md](../NVIDIA-STACK.md) for product boundaries. Decision-specific encoding belongs to [cuOpt problem formulation](../cuopt-numerical-optimization-formulation/SKILL.md).

## Start with the user's question

1. Capture what the user needs to understand or decide and how the answer will be used.
2. Establish entity/population, decision owner, time horizon, units, and comparison baseline. Ask only for missing information that could change the answer or authorize a different operation.
3. Separate observed facts, derived quantities, predicted outcomes, assumptions, choices, requirements, and preferences. An estimate is not a fact; a proposed action is not approval.
4. Inspect available context through the lifecycle's approved discovery tools. Reuse confirmed definitions rather than asking the user to restate them. Surface contradictions; do not silently choose a convenient interpretation.
5. Confirm a concise translated question, material gaps, and proposed next step. Keep exact field names and tool contracts backstage.

Separate undecided user preferences from discoverable facts. Use approved read tools to resolve available definitions, source bindings and capabilities before claiming they are missing. A user-selected active/current context can be resolved against workspace metadata; the user need not restate its internal identifier. Do not turn a resolvable factual lookup into a clarification loop. A selected snapshot's declared reporting horizon is a context fact; a new intervention's affected period is a separate user choice. A registered schema or term is not proof of populated evidence: inspect row populations or records, and distinguish inputs from scenario outcomes. Zero rows in one representation do not negate evidence in separate result artifacts. Conversely, discovering a supported resource or scenario does not select it on the user's behalf when that choice remains genuinely open.

Relative time needs an explicit reference. If no calendar mapping exists, use the declared period/offset system and ask for clarification. An unspecified resource, amount, or affected period is not permission to apply defaults. Available scenario data describes what was tested, not what this user now intends. In a fresh conversation, do not inherit choices from unrelated prior questions or from registered tool parameters. Ask for material missing choices first. Briefly naming a relevant existing example may help the user choose, but defer its numerical comparisons and recommendations until that scope is confirmed.

## Decide whether a decision model is needed

- Retrieval, arithmetic, or an unconstrained ranking may suffice.
- Choices interacting through capacity, dependencies, timing, or other constraints can need optimization with **one objective and any meaningful number of options**.
- Quantities can be divisible flows, integer lots, or a mixture. Membership suggests binary choices, but neither wording nor a column name proves the required variable type.
- A fixed-horizon plan cannot automatically answer a sequential/adaptive decision or a causal intervention question. State what it leaves out.
- Check reuse: an accepted result may already answer the question if its input, policy, population, horizon, validity, and intended use still match. “Latest” is not a reuse policy.

## Requirements versus preferences

Ask **“What makes a solution unacceptable?”** and **“What makes one acceptable solution better than another?”**

Constraints exclude solutions; preferences rank them. Resolve ambiguity by consequence, not phrasing. Do not default an uncertain legal, safety, contractual, or physical requirement to a soft penalty. Proposed relaxations require explicit review before execution.

Elicit only relevant structure: bounds, coverage, exclusions, dependencies, shared resources, timing, and limits on changing the current plan. Capture the purpose and authority of each requirement, not just its numeric value.

Preserve approved objectives, priority rules, and weights with their units and provenance. Do not invent extra objectives, scalarization weights, fairness limits, or a frontier to make the analysis look richer. When preferences genuinely conflict and remain unsettled, offer comparison, interactive exploration, or a frontier rather than silently deciding for the user.

## Measures and aggregation

Every success measure needs a population, grain, unit, direction, and definition:

- Additive quantities sum only over disjoint records of the intended population.
- Rates require their actual numerator, denominator, and weighting. A ratio of totals is generally not the mean of row percentages.
- Min/max measures apply only when weakest/best-member semantics match intent.
- Interactions, uncertainty, and nonlinear utilities need explicit assumptions; do not replace them with an arbitrary score.

Check objective-space outcomes **and** decision-space actions. Equal aggregate outcomes can hide different allocations or affected entities. Correlated objectives are a reason to review redundancy, not authority to discard a stakeholder's goal.

## Uncertainty and scenarios

Distinguish missing facts from uncertain futures and controllable choices. Ask for plausible ranges and their basis when relevant; do not silently use range midpoints. A hypothetical run can be useful if assumptions are explicit and its claims remain conditional.

A user-specified exploratory range resolves magnitude scope for that comparison. Reasonable, disclosed sampling points within it are analytical design choices; do not require the user to select every intermediate point. This does not authorize choosing a missing range, resource, affected period, objective or policy from available profiles. Respect any explicit sampling or execution constraints.

Name exactly what each scenario changes and holds fixed, including dependent quantities. Coverage should match the claim: a few cases support triage, not broad robustness. Hand approved scenario scope to [cuOpt numerical optimization](../cuopt-numerical-optimization-api/SKILL.md); the formulation owner decides whether scenarios share decisions or require a coupled model.

## Handoff and iteration

Produce a compact contract:

**question → population/time/units → measures and baseline → choices and requirements → assumptions/gaps → permitted next operation and validation needs.**

Data collection owns source acquisition and validation; predictive modeling owns target/split/evaluation; optimization formulation owns variables/equations; solving owns execution and diagnosis. A framed question is not proof those stages are ready or authorized.

When a result is rejected, ask which action, outcome, or change from baseline is unacceptable. Distinguish an absolute limit from a change limit and a hard requirement from a preference. Record the reason, version the changed contract, and reroute. Exploratory results may reveal missing requirements; they do not authorize acting before those requirements are resolved.
