# Supply-chain decision: analysis questions

A supplier cut the next shipment. How should sites share what arrives?

Answer the six questions below in order; each answer carries its evidence into the next. Choose your own methods and write short scripts in `scripts/` (outputs in `outputs/`). Read `RUNTIMES.md` for what is available and the skills in `.agents/skills/` for guidance. Write each answer to `answers/q1.md` … `answers/q6.md`, and for question 5 also write `answers/q5.json` as a list of `{"case", "supply", "premium_usd", "current_allocation": {site: units}, "candidate_allocation": {site: units}, "current_order_gap": int, "candidate_order_gap": int, "current_cost_per_gap_unit_usd": number|null, "candidate_cost_per_gap_unit_usd": number|null}` (cost per gap unit = `premium_usd` divided by the units of order gap that policy closes compared with its own baseline gap, rounded to 2 decimals; null when the premium is 0 or no gap is closed), and in `answers/q5.md` a table with one row per case and policy showing allocation, order gap, premium and cost per gap unit, and for question 6 also `answers/q6.json` as `{"proposed_case", "allocation": {site: units}, "status": "PROPOSED_FOR_REVIEW", "pending_confirmations": [..]}`.

Ground rules: use the approved `scenario.json`; cite sources and computed outputs; keep stock, firm due orders, advisory forecasts and assumptions distinct; label any CPU control as such; report a missing runtime, data or permission as a blocker instead of inventing a result. Results are proposals for human review—no approvals, bookings or releases.

1. **What do we have to work with?** Gather stock, due orders, supply cases and the supplier updates. What do they say, with what authority, and what is missing or uncertain?
2. **What does today's plan do?** Show the current allocation by site and its projected due-order coverage at the need-by date.
3. **Which sites fall short, and when—and why?** Which sites are exposed, by how much and by what date? Which depend on the disrupted supplier?
4. **What might demand be, and what allocation follows?** Forecast next-period demand where the history supports it, compare methods, and propose an allocation.
5. **What if it gets worse, or we pay to expedite?** Re-run the deeper-shortfall and paid-expedite cases. How does the candidate compare with current rules on identical assumptions?
6. **What should we take forward, and why?** Recommend what to retain, revise or carry forward for human review, with pending confirmations and links to scripts, outputs and backend receipts.
