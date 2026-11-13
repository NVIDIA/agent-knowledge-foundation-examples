# Reading Sensitivity, Frontiers, Scenarios, and Audits

## Duals: Shadow Prices and Reduced Costs

Exact *local, first-order* marginals at the current optimum, for LP/QP with an objective:

- **Shadow price** (constraint dual) = ∂objective/∂RHS — what one more unit of the constraint's limit is worth at the optimum.
- **Reduced cost** (variable dual) = the objective marginal on a variable's active bound — how close an unused option is to entering, or what a forced commitment costs per unit.

**Availability**: LP/QP only (a MILP has no meaningful duals — expect empties; use binding-slack inspection and scenario deltas there, and *say* the estimate is an estimate). Duals require an objective and an optimal solve. When marginals come back empty, diagnose in order: status optimal? sensitivity actually requested on this solve? integer model? Basis information exists only for simplex solvers; interior-point methods populate marginals with no basis — expected, not a bug.

**Decision rules**:
- A constraint with slack always prices at zero — loosening a non-binding limit buys nothing.
- A binding constraint *usually* prices nonzero — but under degeneracy a binding constraint can price at zero. Never encode "binding ⇒ nonzero price".
- Safe directions of complementary slackness: in-use (strictly between bounds) ⇒ reduced cost ≈ 0; reduced cost ≠ 0 ⇒ the variable sits at a bound. The converse ("unused ⇒ positive reduced cost") holds only at a unique optimum — under alternate optima an unused option can price at ≈ 0 (it could swap in at essentially no cost). Assert only the safe directions in checks.
- **Signs**: shadow price sign = objective sense × constraint direction (minimize: binding ≤ prices ≤ 0, binding ≥ prices ≥ 0; both flip under maximize; equality duals are sign-unrestricted). Reduced cost sign = objective sense × which bound is active. Read each marginal's sign from its own geometry, never from the objective sense alone.
- An option pinned at a *cap* prices with the opposite sign — "the cap binds; it would take more if allowed" — that's a where-to-invest lever, not a near-miss. An option held up by a *floor* prices as the cost of the commitment per unit — present it as what the contract costs.

**Validity caveats (the honesty layer)**:
- Duals are local rates *at* the reference optimum. Say which solution you're quoting — a shadow price without its anchor point is phantom precision. Unless your tool reports ranging intervals, present "about X per unit *here*", never "this holds until the limit reaches Y".
- **Price a real move with a re-solve, not the dual**: over a finite change the active set can shift and the realized gain lands below rate × increment. The dual picks the lever; the re-solve prices the move.
- **Degeneracy is the universal caveat-generator**: at degenerate optima duals are non-unique — two valid solves can report different, equally correct prices. Treat any single dual defensively: lead with *which* levers bind and the direction each pushes; present the number as a rough local rate.
- Rates are in each constraint's own units — different levers are different currencies. Rank levers by rate × the increment the user could realistically negotiate, filtered by three lenses: impact (the price), controllability (can this limit actually move?), uncertainty (is the input behind it shaky? then quantify with a scenario before committing).
- Strong-duality cross-check: at an LP optimum, Σ (shadow price × RHS) over binding constraints reconstructs the constraint contribution to the objective — a useful validation identity.

**The division of labor: duals rank what to perturb; scenarios quantify the result.** A dual is an instantaneous rate at today's optimum; the scenario re-solve is the finite-change confirmation. Route action back to framing: a large shadow price says where relaxing *would* pay — not that the limit must move ("is this cap firm, or a target we could negotiate?").

## Reading a Tradeoff Frontier

**Quality gates first**: all points solved to optimality? any variation in the primary (if not, the objectives aren't in tension)? at least 3 interior points? Is the returned set complete or truncated — if a sample, say so before the user reasons about coverage. A time-capped run is best-so-far: per-point claims may hold; "this is the whole frontier" does not.

**The five-part frontier read**: (1) trade-off table — both objectives per point plus the marginal rate between consecutive points (recompute the secondary from solution variables; the solver reports only the optimized one). (2) **Knee detection**: the knee is where the marginal-rate *ratio* jumps most — not where the absolute rate is highest (that's always the endpoint). Mark the point *before* the jump ("costs jump beyond here"); exclude anchors from candidacy; on a flat frontier say "no knee". Prefer exact dual slopes over secants when every point carries one (secant ratio peaks can sit a point off on curved frontiers); secants are the MILP fallback. (3) **Regime shifts**: diff solution variables between consecutive points — entities that activate, deactivate, or shift >50% are the structural story ("moving from 70% to 80% coverage opens a fourth site and three new routes"). (4) Visualization with the knee and anchors marked. (5) Business narrative: characterize 2–3 regions ("efficient zone", "premium zone") and frame the knee as the default recommendation.

**Shape vocabulary**: linear (constant rates — predictable trades), convex (later gains cheaper — push further than expected), concave (costs escalate — stop near the inflection), discontinuous (clusters = distinct strategy families with no smooth transition). Don't force a smooth story onto noisy combinatorial frontiers — "the tradeoff is uneven" is honest.

**Rate guards** — a rate is a quotient, and three flags mark misleading ones: *degenerate* (denominator ≈ 0: two solutions tie on the paying objective — a tie, not a cliff), *flat* (numerator ≈ 0: the step bought nothing — narrate as "more A buys no B here", never as a knee), *co-improvement* (both objectives improved; the tradeoff is being paid in a third objective — don't read it as cost-per-unit). Lead with the median rate as the honest "typical price"; the max can be an artifact.

**Frontier validation invariants** (assert with a margin, never strictly — degeneracy makes duals non-unique and lets binding constraints price at zero): non-dominance (ordered by the secondary, the primary is monotone); on convex frontiers the dual is monotone along the sweep; each secant is bracketed by its endpoint duals (in product form to avoid division). "The marginals drove the search; the model checks the result."

**Correlation narration**: translate computed cross-objective correlations into domain language ("revenue and effort are the core tension"), not statistics. Strongly positive pairs are redundancy candidates — route back to framing ("do these measure different things for your decision?"), never silently drop an objective. A pair that looks uncorrelated linearly but tracks by mutual information usually hides a threshold or plateau — look at the scatter before treating them as independent.

## Scenario Results

- Present per-scenario what varied and what was held fixed; flag a scenario that varies more than its name implies.
- **Tail framing**: report expected, worst-case, best-case, and CVaR (the mean of the worst α-fraction of scenarios — "when things go wrong, how bad is wrong?"). Lead with expected for value comparisons; lead with CVaR/worst-case for risk-averse, regulated, or near-cliff users. Flag wide ranges rather than hiding them in the mean. With a single scenario the tail numbers collapse to an echo — never present that as "stable across futures".
- **Regret**: "how much worse than the best I could have chosen, had I known the future?" Lead with minimax regret for one-shot, hard-to-reverse decisions ("whatever future hits, this pick is never far from the best you could have done"). Distinct from the conversational regret probe used in elicitation — don't conflate. A finalist that's infeasible in some scenario is the headline, not a footnote. A scenario that kills *every* plan is a model-level finding, not a mark against any particular plan.
- Ideal-point "expected values" (best-per-objective across scenarios) are a theoretical ceiling no single plan achieves — always caveat.

## Feasibility Audits (whole-space guarantees)

An audit asks what's true across the *entire feasible region* — every legal plan, not just the efficient ones. Mechanics: encode the property's negation; INFEASIBLE proves the property holds. Verdict discipline:

| Verdict | Present as |
|---|---|
| Holds | "Across every feasible plan, [property] holds — a proof, not a spot-check." Scope it to the current constraint set; re-audit after edits. |
| Violated | The witness is a concrete counterexample plan — present it entity-native, then the lever: if the property *must* hold, encode it as a constraint (it currently isn't one). |
| Feasible (probe) | "The constraints are satisfiable — here's one plan." Never inflate into "all plans comply". |
| No feasible plan | The constraint set over-constrains — route to infeasibility diagnosis. |
| Holds vacuously | The feasible region is empty — surface that first, never report the property as a win. |
| Inconclusive (time limit) | Undetermined. **A non-result is not a proof.** |

An empty-plan witness ("select nothing" breaks the property) is itself a finding — the model allows doing nothing; add a floor if at least one pick is required. Distinguish the audit's proof from frontier observation: every efficient plan including X is evidence; only an exclusion solve or audit makes it a theorem.
