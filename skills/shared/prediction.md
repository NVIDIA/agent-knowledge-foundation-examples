# Shared predictive task and evaluation contract

Common required guidance for cuML and Kumo prediction, not a separately routed skill.

Own **predictive task design and evidence quality**, not general discovery, source acquisition, estimator API syntax, or optimization. The business question determines the target, split, and metric; the model comes last. See [NVIDIA-STACK.md](../NVIDIA-STACK.md), [cuML execution guidance](../cuml-machine-learning/SKILL.md), and [Kumo execution guidance](../kumo-prediction/SKILL.md). Current Kumo client syntax belongs in [the adapter reference](../kumo-prediction/references/kumo-adapter.md).

## Define the task before fitting

Record entity/target grain, label meaning and unit, prediction time, available context, horizon, output population, intended use, baseline, and primary quality gate. Classification, regression, forecasting, ranking, and link prediction have different output and evaluation semantics. Inspect labels and confirm meaning; numeric codes need not be continuous targets, and a schema alone cannot decide whether links mean new connections or repeat interactions.

Probe multi-label shapes, including multiple labels for the same entity/time. Separate valid repeated observations from duplicate-key errors. Declare the complete output key: entity alone may be insufficient when there are classes, time steps, ranked items, or prediction anchors.

Inspect existing model outputs before proposing retraining. Reuse only when target, population, input/policy identity, time boundary, validation, and intended use remain compatible. Similar column names or a recent timestamp are not enough.

## Time and split discipline

- Split to match deployment: future-period forecasts require temporal evaluation; unseen-entity generalization needs entity-aware separation. Random splits are appropriate only for the claimed exchangeable population.
- Build splits before learned preprocessing, feature selection, calibration, or tuning. Fit those transformations only on permitted training/development data; keep final held-out evaluation separate.
- Distinguish event/effective time from ingestion/availability and revision time. A historical row is not proof that its final value was known at the origin.
- Inclusive versus exclusive cutoffs depend on actual availability and timestamp resolution. Do not assume same-day facts were unavailable or available merely because the operator is `<` or `<=`.
- Known-future plans need version/availability evidence. Unverified inputs may support a labeled retrospective or hypothetical experiment, not certified real-time predictive performance.
- Keep held-out labels outside model inference inputs. Labels retained separately for evaluation are not inherently leakage; serving them to the predictor is.

## Select the simplest justified method

Use a meaningful simple baseline under the same information boundary. Compare explicit-feature tabular methods, time-series methods, or relational/graph methods according to the signal and downstream need, not product preference.

Relational complexity is useful when relationships provide predictive information beyond the row's own features. Verify key semantics and graph time boundaries; matching column names is not proof of a valid relationship. Explicit-feature alternatives and relational models remain distinct evidence classes.

Feature inclusion follows a declared allowlist and prediction-time availability. IDs may be keys, categories, or leakage proxies; do not blindly include or drop all of them. Compute graph features and target-derived aggregates only from the permitted context. A task can forbid a feature even when it is temporally available.

## Evaluate and diagnose

Choose metrics that reflect use: error magnitude, ranking, calibrated probabilities, rare-event precision/recall, or decision-relevant loss. Accuracy alone can hide class imbalance; a good ranking can coexist with poor magnitudes. Freeze the primary metric and critical cohort gates before final evaluation.

Compare model and baseline on exactly aligned held-out keys. Check missing/extra/duplicate keys, non-finite values, probability bounds, prediction range, residual distribution, and cohort performance. Overall averages can conceal critical failures; state whether cohort definitions overlap.

A very large lift is a hypothesis to inspect, not automatic proof of either leakage or excellence. Check label derivatives, availability, split contamination, baseline fairness, and deliberately learnable synthetic structure. Synthetic mechanics and scale are not expected production lift.

Poor performance can reflect weak signal, wrong target, distribution shift, preprocessing, regularization, numerical conditioning, or under/over-fitting. Use evidence to choose a control; do not universally prescribe more epochs, a learning-rate change, or a different graph depth for every estimator. Preserve failed candidates and separate development choices from final evaluation.

## Downstream handoff

Persist full-precision predictions with complete keys, units, horizon, source/feature/split/model identities, uncertainty where available, and quality receipts. Join by key, never position. Undo target scaling before downstream consumption.

Any grain change needs an explicit bridge and aggregation rule. Additive expected quantities may sum; probabilities and rates require the intended event/population semantics and weighting, not an automatic mean. Interval aggregation also requires assumptions about dependence; summing marginal quantiles is not generally a calibrated aggregate interval. If reporting summed row-level bounds, label them as descriptive sums and explicitly disclose that aggregate coverage is not established. Do not present row-level held-out coverage as calibration of that summed range.

Hand prediction-to-decision conversion to [the shared forecast-to-optimization contract](forecast-to-optimization.md). Forecast quality does not prove the resulting decision is feasible, optimal, approved, or safe. Missing keys, failed quality gates, and unknown time evidence must remain visible rather than being silently imputed or relabeled.
