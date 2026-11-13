# Shared forecast-to-optimization handoff

A required boundary contract of predictive and formulation skills, not an independently selectable skill. [Portable contract](contracts/forecast-to-optimization.yaml).

Read [`../NVIDIA-STACK.md`](../NVIDIA-STACK.md). Use `cuml-machine-learning` or `kumo-prediction` for prediction semantics, then compose `cuopt-numerical-optimization-formulation` and `cuopt-numerical-optimization-api` for cuOpt execution.

## Contract

1. Freeze the downstream decision grain before accepting predictions. Every row must carry the full business key expected by cuOpt, not an array position or an unstable model index.
2. Preserve `prediction_origin`, context cutoff, target horizon, model or endpoint identity, source/feature/split identity, value, unit, and evidence class. A prediction is modeled evidence, never an observed fact.
3. Require leakage-safe held-out evaluation and a named baseline. A model that misses its quality gate may remain valid model evidence, but it cannot silently become a decision coefficient approved for the production plan.
4. Materialize the complete expected key set independently. Reject duplicate, missing, extra, null, non-finite, negative-when-impossible, stale, invalid, superseded, wrong-unit, and out-of-horizon prediction rows.
5. Validate key equality before conversion to host arrays or solver vectors. Join by the full stable key, sort only for deterministic serialization, and prove that shuffling rows cannot change the resulting parameter map.
6. Record the aggregation rule when prediction grain differs from decision grain. Summing rates, averaging totals, or mixing daily and weekly quantities without a declared conversion is invalid.
7. Map point forecasts and uncertainty deliberately. A point estimate may parameterize the base case; an upper interval or quantile may parameterize a named upside scenario. Do not add an uncertainty bound to a point forecast, double-count it, or present a calibrated interval as a probability distribution it does not represent.
8. Keep fallback rows explicit. A seasonal baseline, conservative default, or planner-entered quantity must have its own method identity and fallback reason; it cannot inherit the cuML or Kumo model label.
9. Carry accepted forecast identity into every cuOpt run and keyed decision receipt. A scenario must state whether it mutates demand after forecasting or uses a separately versioned forecast; never overwrite the base forecast in place.
10. Independently reconstruct the cuOpt parameter table after any device-to-host boundary and verify row count, key hash, units, finite values, and totals before model construction. When a product/week supply row joins to many demand regions, totals must be computed once at the source grain; never sum the fanned-out supply column.
11. When a forecast is reconciled with a max-supply schedule, validate both total quantity and timing/product compatibility. Aggregate supply exceeding aggregate demand does not prove feasibility: report product-level mismatch, timing-locked backlog, and unallocated or stranded supply separately.
12. Retain valid forecast evidence if optimization fails. Conversely, a feasible solver result does not repair an invalid or leaked forecast handoff.
13. Keep recommendations uncommitted unless an authorized execution system returns a separate approval or commit event.
14. For durable reuse, save the complete forecast/interval table and the accepted planning slice with their native numeric precision and run identities. Re-read them, validate that the planning slice is an exact keyed subset, and join each persisted decision's demand back to that forecast. A post-forecast scenario multiplier must remain explicit; allow only its declared numeric-rounding tolerance, not arbitrary deviations hidden by aggregate totals. Keep historical aggregate context distinct from a proven known-at-origin feature snapshot.

## Point-in-time evidence

- Audit actual arrivals separately for training targets, calibration targets, embargo/excluded history, and each feature's real lookback. Late rows somewhere in history do not by themselves prove leakage in the selected model; complete targets do not prove that every feature was known.
- Preserve the cutoff convention (`known_at <= origin` versus strictly before it), timestamp granularity and records exactly on the boundary. Do not silently compare audits using different conventions.
- With corrections, report late-event count, absolute late quantity, signed target difference and changed target keys. Net cancellation or zero-quantity events must not hide incomplete provenance.
- Keep whole-source GPU checks, independent CPU sample parity and saved-row/metric replay separate. A sampled CPU check is not a full CPU replay.
- Passing target-arrival checks does not certify future promotion/price plans, source access, calendar semantics, or ontology-at-entry. Those need their own versioned evidence before production handoff.

## Required handoff table

At minimum, carry:

```text
business entity key(s)
target period or timestamp
prediction origin and context cutoff
forecast horizon
predicted value and unit
interval or quantile with calibration identity, when used
model/endpoint and run identity
source, feature, and split identity
valid and superseded state
fallback method and reason, when applicable
```

## Minimum negative probes

Prove that the validator independently rejects:

```text
duplicate key
missing expected key
non-finite prediction
wrong unit
stale model or origin
out-of-contract horizon
invalid or superseded row
label or future-derived value presented as a forecast
changed serialized forecast/decision value despite refreshed file hashes
```

Also prove that a harmless row permutation passes and preserves the keyed parameter map.

Each probe should introduce one defect and fail for only the intended reason. Preserve these as validator evidence, not as candidate solver inputs.

## Failure behavior

Fail closed when key completeness, point-in-time identity, model quality, units, aggregation, uncertainty semantics, or validity state is unknown. Report usable forecast evidence and rejected rows separately. Do not invoke cuOpt with a partially aligned vector unless the business contract explicitly permits a typed fallback and every fallback row is visible in the receipt.
