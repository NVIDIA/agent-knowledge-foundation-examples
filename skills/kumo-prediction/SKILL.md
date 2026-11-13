---
name: kumo-prediction
description: "Execute point-in-time relational predictions through Kumo with validated graph/task identity, held-out baselines and keyed downstream outputs."
status: nvidia-stack-adapted
---

# Kumo prediction

Own **relational predictive execution and evaluation**. [Runtime contract](runtime-contract.yaml) · [NVIDIA stack](../NVIDIA-STACK.md). Required shared guidance: [prediction design/evaluation](../shared/prediction.md) and [forecast-to-decision contract](../shared/forecast-to-optimization.md). Installed API syntax and task output shapes belong in the [Kumo adapter reference](references/kumo-adapter.md).

## Plan and execute

1. Establish the target entity, label meaning/unit, prediction anchor/window, context availability, output population, baseline and evaluation gates. Distinguish new links from repeated interactions; data types alone do not answer that question.
2. Verify that relational context supplies useful information for the question. An explicit-feature cuML baseline is a separate candidate, not an implementation of Kumo. Do not force a graph because foreign-key columns exist.
3. Build the approved relational graph from source-backed tables with verified key, relationship, role and time semantics. GSF semantic links are not automatically Kumo graph edges. Fingerprint graph/schema/context and exclude unavailable post-anchor facts and revisions.
4. Use the supported client and typed task/PQL path. Verify actual endpoint readiness separately from client-side capability descriptions. Never invent engine endpoints or silently replace a blocked Kumo run with cuML under the same identity.
5. Persist task-dependent output keys: entity, anchor, class, ranked item or forecast step as applicable. Join by the complete key, never row order; validate expected counts, uniqueness, finite values and valid probability/score semantics.
6. Independently evaluate against an appropriate baseline on aligned held-out keys and relevant cohorts. Retain failures, uncertainty and context gaps; a successful endpoint response is not evidence of predictive utility.

## Output and boundaries

Return graph/task/source/model/endpoint identities, keyed predictions, split and evaluation receipts, uncertainty or score semantics, and unresolved gaps. Keep credentials out of receipts. Explanations or embeddings are not independent causal evidence or extra business-row populations without a declared schema.

Downstream aggregation and forecast-to-decision conversion must follow the shared contract, with explicit time, units, dependence and fallback assumptions. Model output does not authorize execution, and a feasible optimizer cannot repair a leaked or misaligned predictive input.
