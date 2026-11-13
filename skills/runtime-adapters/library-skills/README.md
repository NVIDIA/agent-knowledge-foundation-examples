# Local library-skill compatibility contracts

These YAML files are **local integration artifacts**, not upstream library files.
Catalog v3 maps each applicable canonical skill's `runtime_contract` to
`runtime-adapters/library-skills/<canonical-name>.yaml` (relative to `skills/`).
Discovery and Kumo retain their existing contracts and need no adapter mapping.

Seven compatibility contracts preserve the task-specific judgments, deterministic
operation obligations, artifacts and gates from revision
`649e83c9666a5302d3c2e5eaccdc2b43c3c17cfb`. Ontology combines modeling and
publication; the cuOpt numerical API combines solve/diagnosis and scenario
analysis. Handoffs use active canonical identities. The two Ontology adapters
also retain their upstream assets' workflows, required fields, statuses and
fail-closed conditions. Provenance is metadata, not an archive guidance dependency.

The other nine contracts explicitly support **guidance only**. Their empty
`deterministic_operations` lists are intentional: no analytical execution is
implemented for these new specialist roles by this integration.

All adapters have `execution_authority: none`. The operation lists in the seven
compatibility contracts describe requirements for separately approved runtimes,
not callable implementations, authorizations, or evidence that anything passed.
Plans, examples and proposed validations must never become fabricated receipts.
No adapter reads archived skills at runtime or modifies upstream skill copies.
