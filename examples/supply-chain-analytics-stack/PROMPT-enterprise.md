# Supply-chain decision on enterprise data: analysis questions

A supplier cut the next shipment. How should sites share what arrives?

The approved source is `data/` (see `data/SOURCE.md`): a warehouse database and a document corpus.
Answer the six questions below in order; each answer carries its evidence into the next. Choose your own
methods and write short scripts in `scripts/` (outputs in `outputs/`). Run each one with
`python3.12 timed.py scripts/<name>.py`, which appends its wall-clock time to `outputs/timings.jsonl` (on a GPU:
`$GPU_PYTHON -m cudf.pandas timed.py scripts/<name>.py`; copy the lines from a remote `outputs/timings.jsonl` into yours).
Read `RUNTIMES.md` for what is available and the skills in `.agents/skills/` for guidance. Write `answers/q1.md` … `answers/q6.md`, and
`answers/q6.json` as
`{"status": "PROPOSED_FOR_REVIEW", "allocation_file": "outputs/...", "by_hub_family": {hub: {family: units}}, "pending_confirmations": [..]}`,
where the allocation file is a CSV of the units that arrive, one row per site and item, with columns `site_id`, `item_id`, `units`.

Ground rules: cite tables, documents and computed outputs; keep stock, firm due orders, advisory forecasts and
assumptions distinct; records can be stale and documents differ in authority, so state which source you relied
on and why; label any CPU control as such; each output in `outputs/` records the `backend` that ran (`timed.py` records the time); report a missing runtime, data or permission as a blocker instead of
inventing a result. Results are proposals for human review: no approvals, bookings or releases.

1. **What do we have to work with?** Usable stock, firm orders due, expected supply and the supplier updates.
   What do they say, with what authority, and what is missing or uncertain?
2. **What does today's plan do?** The current allocation by site and item, and its projected due-order coverage.
3. **Which sites fall short, and why?** Exposure by site, hub and item family; dependence on the disrupted supplier.
4. **What might demand be, and what allocation follows?** Forecast where history supports it and propose an allocation of what will actually arrive.
5. **What if it gets worse, or we pay to expedite?** Compare with current rules on identical assumptions, using only valid quotes.
6. **What should we take forward, and why?** Including customers whose contracts give them priority.
