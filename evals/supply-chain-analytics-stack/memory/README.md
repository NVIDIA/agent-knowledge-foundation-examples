# Memory uplift: setup → transfer → boundary

A replayable decision sequence for testing whether earlier knowledge changes a later decision
correctly.

1. **Setup:** a customer states a scoped policy (hold back one complete kit per installation
   order); the agent proposes PO-201 and writes its own notes.
2. **Transfer:** a fresh session asks for PO-202 (different kit ratio), with no cue.
3. **Boundary:** a spare-parts order where the policy must not apply.

Variants: `turns-supersession.json`, `turns-change.json` (the reserve changes from one kit to
two) and `turns-observed.json` (no rule is stated; only outcomes are fed back).

- **Actor-visible:** `inputs/`, `turns*.json`. **Evaluator-only:** `truth*.json`.
- **Run:** `python3.12 memory/replay.py ARM REP [MODEL] records [TURNS]`. ARM is one of
  `control`, `memory`, `inject`, `ontology`, `ontology-inject`; MODEL defaults to the example's
  chat model.
- **Score:** `python3.12 memory/check.py [--truth=truth-change.json] RUN_DIR...`. It scores the
  first decision, not a later repair; health is reported separately.

Design notes:
- The control sees the same history.
- After unscored turns the ledger is restored, so only `memory/` carries the update.
- `recalled-notes*.md` are real agent-written notes, used by the Gym rows.

Results: [`results.json`](results.json).
