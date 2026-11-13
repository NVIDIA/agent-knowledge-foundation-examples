# Stakeholder Communication and Preference Elicitation

## The Six-Part Stakeholder Template

Present any solved result in this order, every part traceable to returned data:

1. **Problem context** (2–3 sentences): what was solved and why.
2. **What was decided**: the actionable output first — key selections/allocations and the objective value in business terms. Frame the chosen plan as *a chosen tradeoff among efficient options*, never "the best".
3. **Why these decisions**: the drivers, with real entity names — which constraints and coefficients selected each item, which excluded the others.
4. **Solution quality / confidence**: certification status ("each point optimal for its tradeoff", "within X% of best possible"), quality flags relayed verbatim (a provably-optimal single-option corner plan is optimal but usually signals a missing constraint — optimal ≠ actionable), scenario robustness if run. On a multi-objective result, never report a lone "gap %" as the confidence story.
5. **Business impact**: objective and key metrics against a baseline or target when reference points exist ("$1.2M — a 15% reduction vs the current allocation").
6. **Next steps**: validate with domain experts, stress-test the top-ranked lever, implement — and carry any unresolved quality flag here explicitly rather than silently omitting it.

**Open with a decision trace** when the pipeline had stages: one line with the concrete numbers ("from 42 options, the search mapped 31 efficient plans; you kept 3 finalists; the exact pass confirmed each") — every figure from a named result, stages without numbers dropped rather than asserted.

## The Why-Triplet

The three questions every decision maker asks — answer each from returned data, in the user's entities:

- **Why was X selected?** → its constraint/cost position: "X is in every efficient plan — the lowest-cost way to clear the quality bar."
- **Why was Y excluded?** → dominance or a near-miss: "Y costs more for no gain", or "Y would enter if its return improved by ~[reduced cost]."
- **What's blocking better than Z?** → the binding constraint and its price: "the capacity cap — each extra unit buys ~[rate] of [objective]." When a limit has a recorded purpose, present the purpose beside the price — a rule shown without its reason invites relitigating a decision already made.

Evidence sources by model class: LP/QP → exact marginals; MILP or structural questions → binding-slack identification and scenario deltas.

## Preference Elicitation

**Progressive narrowing**: overview (extremes + balanced) → "if you could improve only one objective, which?" → sharpen with a concrete trade ("20% more revenue for 10% less satisfaction — worth it?") → confirm the ranking. The most revealing questions are marginal: "how much effort would you accept for $50K more revenue?", "at what point does more revenue stop being worth it?", "if two plans tie on revenue, what breaks the tie?" Once a ranking exists, use it to filter dominated-given-priorities solutions.

**Regret as tiebreaker and stopping rule**: when finalists are close, flip the question — "if your priorities turn out wrong, which pick would you regret least?" When the regret gap between finalists is small, more probing won't change the decision: say so and let the user pick.

**Decide now vs learn more**: the other stopping question is whether more *data* could change the pick. Could a plausible re-score of a low-confidence input flip which finalist wins? If not, deciding now costs nothing — say so plainly. If one uncertain input genuinely separates the finalists, name it, note what resolving it costs, and let the user weigh that against the regret gap. Information has value only when it can change the action.

**Behavioral signals beat stated priorities**: gravitating toward certain solutions, repeatedly asking about one option, avoiding extremes — surface the pattern rather than silently inferring ("you keep returning to the lower-cost options — should we focus there?"). When the user waffles: normalize it (preferences form through exploration), surface the stated-vs-revealed gap, use the regret frame, offer a concrete next step.

**Dominance explanation**: strict dominance stated plainly ("3 beats 7 on both — eliminate 7"); preference-conditional dominance after a ranking ("given revenue first, 2 and 5 are dominated"). When solutions are within a few percent on everything, say "very similar", not "dominated" — the claim is fragile.

## Recommendation Calibration

| Signal strength | Evidence | Style |
|---|---|---|
| Strong (2+ signals) | stated preferences + gravitation + constraints reflecting priorities | recommend confidently, with the why |
| Moderate (1 signal) | one stated priority or one focus solution | recommend with a caveat and a confirming question |
| Weak (none) | nothing expressed | don't recommend — present a concrete tradeoff between two solutions to draw preferences out |

A rule induced from few rated examples is a hypothesis to confirm, not a constraint to apply — corroborate before acting on it.

## Curation (building the decision shortlist)

- Curation belongs to the user: surface candidates (extremes, balanced, knees), then ask which resonate and what to name them. Names should capture the *why* ("Quick Wins" beats "Low Effort").
- What a user curates reveals considerations scores don't capture (political viability, team enthusiasm) — treat curation as preference evidence, potentially more reliable than stated priorities. An empty shortlist after real exploration is also signal: "none of these grabbed you — what's missing?" usually reveals an uncaptured constraint or objective.
- After each re-solve, report shortlist survival and explain eliminations by the change that caused them. Once the shortlist has 3+ entries, it *is* the decision set — present it first, the full frontier as background.
- A shortlisted plan an exact pass proves dominated is a re-curation, not a footnote — a shortlist you know is beaten is indefensible.
- Relay per-finalist quality flags verbatim (empty plan, single-option concentration, values pinned at bounds); the keep-or-fix call is the user's.
- Offer a data export (table of finalists: names, values, selections) at handoff moments; the narrative is yours, the export is the data.

## Group Decisions

Elicit each decision-maker's ranking separately, then treat the profiles like scenarios: a finalist that ranks well under every profile is the coalition-safe default. Present per-profile reads side by side — averaging rankings hides exactly the disagreement the group needs to see. When profiles conflict, name the fairness tension explicitly: maximizing total satisfaction and protecting the worst-off stakeholder point at different picks, and that choice is the group's, not yours. A pick that survives every profile *and* every scenario is the strongest default on both axes.

## Common Misconceptions (correct on sight)

| User says | Explain |
|---|---|
| "Which is the best one?" | All N are optimal at different tradeoffs — which tradeoff matters most to you? |
| "Results aren't good / way off target" | The gap between targets and results reveals genuine tension in the objectives — insight, not failure. |
| "Is it broken?" | The results reflect the real constraints of the problem. |
| "Add more objectives" | More objectives obscure the key tradeoffs — are any of these measuring the same thing? |
