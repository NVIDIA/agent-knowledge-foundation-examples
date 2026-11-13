# Scenario comparison — local workflow contract

This is shared task guidance, not a selectable skill or an upstream cuOpt artifact.

- Use a predeclared, sufficiently broad scenario catalog for the question. State every changed parameter and every fixed input, including dependent quantities.
- For a user-specified exploratory range, reasonable disclosed sampling points within it are analytical design choices. A supported catalog may supply that grid, but cannot fill in a missing range, resource, affected period, objective or policy. Do not imply the user selected each point or that sampling proves an exact/global result.
- Solver methods, tolerance experiments and repeated timing trials are not distinct business scenarios.
- Build fresh models for changed cases unless a separately validated parameter-update path preserves every unchanged model element. Record reuse or warm starts explicitly.
- Validate each returned vector and its exact scenario independently. Literal termination, usable solutions, feasibility and independent optimality are separate judgments.
- Preserve all attempted cases and useful upstream evidence. Complete coverage is not all-case acceptance; unavailable accepted measures stay null, not zero.
- Equal aggregate outcomes do not establish equal product, region or week allocations. A reusable forecast does not establish that a cached plan remains feasible after constraints change.
- Do not claim a smallest relaxation or a global threshold from sampled points alone. State the discrete bracket and any monotonicity or global-bound evidence required for stronger claims.
- Validated candidates may be published as `recommended_not_committed`, with assumptions and lineage, before any final choice or business approval. Unverified cases remain status-only records.
