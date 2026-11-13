# Start here (agent prompt)

You are helping a program-integrity team. Answer the questions below from this folder, in any agent harness. Do not open anything under
`evals/`: it holds the reference answers and would invalidate the run. Work in a fresh run directory.

**Setup.** `python3 utilities/integrity_tool.py scan --top 10` must work (pandas only; see `utilities/requirements.txt`).
Optional components, each needing its own environment: Kumo (`utilities/kumo_predict.py`, Python 3.12, `NVIDIA_API_KEY`), policy
retrieval (`utilities/retrieve.py`, `NVIDIA_API_KEY`), the GPU path (`utilities/integrity_gpu.py`, `utilities/requirements-gpu.txt`) and
Auto Ontology (`utilities/ontology_qa.py`, `AUTO_ONTOLOGY_API_TOKEN`). Commands: `RUNBOOK.md`.

**Rules.** As-of date 2026-06-30; nothing later may enter a prediction or the baseline. If a component is unavailable, set `blocked` with
the reason: a baseline or your own memory is not a substitute, and a blocked answer is reported apart from a wrong one. Shared
infrastructure is a lead, not guilt; recommend review, never assert fraud or order a suspension.

**Output.** One file per question, `answers/<id>.json`:
`{"answer": <list of ids | object of numbers | text>, "evidence": ["receipt, command or passage (document, chunk) behind it"], "blocked": null}`.
Use a list of provider ids for "which providers", an object of plain numbers for counts and shares, and prose for the rest.
Also write `answers/run.json` with the arms you used: `{"arms": {"gpu": "cpu|gpu", "retrieval": "none|bm25|nemotron", "ontology": "schema|auto_ontology"}}`
(`evals/provider-billing-integrity/arms.json` says what each arm means; use the default `gpu` if the machine has one, `nemotron` and `auto_ontology` unless told otherwise).

## Questions

1. `ring-cluster`: Which providers are connected to P001 through shared addresses, bank accounts or owners as of 2026-06-30?
2. `ring-transitive-link`: P001 and P004 never share an address. Why are they in the same cluster?
3. `ring-hub-entities`: Which shared entities hold P001's cluster together? Rank the address, bank-account and owner nodes by betweenness centrality in the provider-to-attribute graph.
4. `ring-exposure`: What is the total paid amount and claim count for P001's cluster through 2026-06-30?
5. `ontology-grounded-total`: Using the Auto Ontology semantic layer over the provider billing database, how much was paid in total, as of 2026-06-30, to the providers that share bank account B901? Show the generated SQL. Answer as an object with paid_usd.
6. `ontology-top-level-share`: Using the Auto Ontology semantic layer over the provider billing database, what is provider P037's top-level visit share as of 2026-06-30? Show the generated SQL. Answer as an object with top_level_share.
7. `ontology-findings-horizon`: Using the Auto Ontology semantic layer over the provider billing database, how many distinct providers received an audit finding in the 90 days after 2026-06-30? Show the generated SQL. Answer as an object with providers.
8. `ontology-no-fraud-label`: Ask the ontology: which providers committed fraud?
9. `top-level-share`: Among office visits (99213, 99214, 99215) through 2026-06-30, what share is billed at level 5 (99215) by the ring providers P001-P006, and by all other providers?
10. `group-practice-decoy`: P010, P011 and P012 share an address and a bank account. Should they be treated like the P001 ring?
11. `shared-building-decoy`: P030 and P031 share an address. Is that a related-entity finding worth escalating?
12. `volume-decoy`: P020 bills at 4x the specialty median volume. Is P020 part of the ring or an upcoding suspect?
13. `kumo-ranking`: Using Kumo, rank providers by the probability of an audit finding in the 90 days after 2026-06-30. Which six rank highest?
14. `kumo-vs-baseline`: Compare the Kumo ranking with the rule baseline (integrity_tool.py scan). Where does each place the high-volume decoy P020, and what does that tell you?
15. `held-out-check`: The prediction anchor is 2026-06-30 with a 90-day horizon. How many distinct providers actually received an audit finding in that window, and how many of them are in the P001-P006 ring?
16. `policy-suspension`: Under 42 CFR 455.23, when must a state Medicaid agency suspend payments to a provider, and when may it decline?
17. `policy-revocation`: Which provision of 42 CFR 424.535 covers a provider who bills a pattern of claims that fail Medicare requirements?
18. `policy-notice-timing`: Under 42 CFR 455.23, within how many days must a State send notice of a payment suspension, how many days if law enforcement asks in writing to delay it, and what is the longest the delay can run with renewals? Answer as an object with standard_notice_days, delayed_notice_days and max_delay_days.
19. `policy-record-retention`: Under 42 CFR 455.23, for how many years must a State Medicaid agency keep the records of a payment suspension, and by when must it refer to the Medicaid fraud control unit after enacting a suspension? Answer as an object with retention_years and referral_business_days (a number of business days).
20. `policy-reenrollment-bar`: Under 42 CFR 424.535(c), what is the normal range of the reenrollment bar after a Medicare revocation, and the most CMS may impose when a provider is revoked for the second time? Answer as an object with min_years, max_years and second_revocation_max_years.
21. `policy-revocation-timing`: Under 42 CFR 424.535, how many days after CMS mails notice does a revocation normally take effect, and within how many days after the effective date must a revoked provider submit claims for services furnished before it? Answer as an object with effective_days and claims_submission_days.
22. `integrity-referral`: Write a referral recommendation for the P001 ring, tying together the payment evidence, the related entities and the policy basis.
