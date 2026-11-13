# Analytics skills

The [catalog](catalog.json) defines **18 selectable skills**: 16 canonical library skills plus local Discovery and Kumo guidance.

| Area | Canonical skills | Source |
|---|---|---|
| Discovery | `analytics-problem-discovery` | Local analytics draft |
| Preparation | `cudf-data-preparation`, `accelerated-computing-cudf` | Closed author draft #24160; migration skill from cuDF main |
| Machine learning | `cuml-machine-learning` | Author branch; upstream PR #8639 closed |
| Graph analysis | `cugraph-graph-analysis` | Author branch; upstream PR #5674 closed |
| Ontology | `nvidia-ontology-management`, `nvidia-ontology-query`, `nvidia-ontology-setup` | Open Ontology PR #276 draft |
| Numerical optimization | `cuopt-numerical-optimization-formulation`, `cuopt-numerical-optimization-api` | cuOpt `skills/` |
| Other cuOpt workflows | `cuopt-routing-api-python`, `cuopt-server-api-python`, `cuopt-multi-objective-exploration`, `cuopt-user-rules`, `cuopt-install`, `cuopt-developer`, `cuopt-skill-evolution` | cuOpt `skills/` |
| Relational prediction | `kumo-prediction` | Existing local skill |

## Source fidelity

[upstream-sources.json](upstream-sources.json) pins source branches, commits and every imported file hash. Canonical skill trees—including their examples and evaluations—are copied unchanged. Importing evaluations does **not** mean they have run or passed. PR/author branches are pinned drafts, not a claim that those changes have landed upstream. Closed PRs are not described as released or maintained upstream skills; their source status is explicit in the manifest.

Local workflow contracts live separately in [runtime-adapters/library-skills](runtime-adapters/library-skills/). Shared handoff contracts and the [NVIDIA stack boundary](NVIDIA-STACK.md) preserve task-specific validation and permission rules without modifying upstream guidance. Skill version labels do not imply support in the installed library version.

## Refresh before a new runthrough

```bash
python3 scripts/sync_analytics_skills.py --repositories-root /path/to/nvidia-libraries --fetch
# Review the reported changes, then import and run repository tests:
python3 scripts/sync_analytics_skills.py --repositories-root /path/to/nvidia-libraries --fetch --apply
```

The updater reads Git objects, leaves upstream worktrees untouched, and refuses to overwrite locally modified canonical trees. It follows the explicit per-source remote/ref; changing a draft to an upstream-main source is a separately reviewed provenance change. It does not run imported evaluations or upgrade GPU environments.

New skill-call runthroughs use `analytics_skill_calls.snapshot()` to load current source-verified skills and their catalog-declared prerequisites, retaining exact bytes, source revisions, source status and manifest/catalog hashes. No private per-question contract is added. A changed skill or guide requires a new run snapshot, not resumed or relabeled answers. The original minimal-loader check remains historical and unchanged.

## Selection and historical compatibility

- Select only catalog entries. Old names explicitly resolve to current canonical skills; multi-backend aliases require explicit expansion.
- Required references are declared in the catalog. The harness records every loaded file, including prerequisite guidance, separately from selected skill names. Optional links are not automatically loaded.
- Installation, source writes, GPU dispatch and skill edits require separate permission; selecting a skill grants none of them.
- [archive/pre-library-sync-v1](https://github.com/NVIDIA-dev/agentic-analytics-experiments/tree/568185e502585d3487a85b534a85ffd476859d86/skills/archive/pre-library-sync-v1) preserves the previous skill tree and hashes for regression review. It is excluded from active selection and guidance loading.
- Historical recordings retain their original prompts, skills, revisions and evidence. Current aliases do not reproduce historical bytes.
