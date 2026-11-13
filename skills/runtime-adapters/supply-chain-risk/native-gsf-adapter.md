# Native GSF adapter reference

Implementation reference migrated from the prior roundtrip card, not a separately selectable skill. Verify endpoints, permissions and replace semantics against the pinned installed GSF revision. The current [publication skill](../SKILL.md) owns the workflow; [runtime contract](../runtime-contract.yaml).

Use this skill for GSF → cuDF/cuGraph/Kumo/cuML/cuOpt → GSF workflows. Follow [NVIDIA-STACK.md](../../NVIDIA-STACK.md). It complements the read-only `ontology-queries` skill. The curated GSF MCP tools are deliberately read-only; never pretend `ask_question` writes a reusable prediction, graph result, or decision into the ontology.

## 1. Export ontology logic into the reasoner contract

Before external execution, resolve and freeze:

- GSF deployment/catalog/ontology revision and compiled readiness receipt;
- business term IDs, descriptions, synonyms, and population boundaries;
- mapped source columns and approved join path;
- SQL attributes used as measures, including expression, units, null semantics, and denominator;
- entity business key, result grain, snapshot/as-of time, and source database;
- answerability evidence for the source question.

Distinguish **UI-managed connection inventory** from environment-managed `CONNECTION_STRINGS`. A zero `/api/connections` count does not disprove an environment connection; check `/api/connections/source`, the intended database, and actual server-side SQL separately. A process-local connector is not server configuration. Never serialize credentials while checking identity.

Keep similarly named source taxonomies separate unless their meaning and mapping are proven. For example, demand-model `family_id` and production-network `family_id` need not share a namespace. Report mapping coverage for the full source and the actual planning cohort separately; unknown planning keys still fail closed.

A retrospective ontology mapping of retained results is useful publication evidence, **not proof that the original reasoner consumed that ontology**. Preserve the original run's unresolved binding and record the later association separately.

Turn this into a machine-readable handoff manifest. The reasoner must use the ontology's population, keys, measures, units, and time boundaries; it may not reinterpret a term from raw column names. Record any transformation from semantic input to graph vertices, model features, or decision coefficients.

## 2. Keep evidence classes explicit

Every output row carries one `evidence_class`:

- `computed_cudf`
- `structural_cugraph`
- `predicted_kumo`
- `modeled_cuml`
- `recommended_cuopt`

Never overwrite an observed source fact with a prediction or recommendation. Results must be append-only/versioned and include:

- `run_id`, `result_id`, `entity_key`, and optional related entity key;
- `metric_name`, value, units, and result grain;
- `snapshot_at` or `anchor_timestamp` and prediction horizon where relevant;
- product/library/model/solver identity;
- source, ontology, input, formulation/feature/graph, and output hashes;
- status, validity flag, uncertainty/gap where available, and failure attribution;
- created timestamp and supersedes/run lineage.

Graph component labels are run-local and must not become durable business IDs without a stable canonicalization policy. Optimization decisions remain recommendations until a separate approval/commit workflow acts on them.

## 3. Edit ontology structure through native YAML export/import

Use native GSF model interchange when the ontology structure itself must change—for example splitting an over-merged concept, changing represented tables, or removing/repointing semantic foreign keys. This is an admin workflow, not part of read-only MCP Q&A.

### Export and backup

1. POST `/api/model/export` with `{"databases": ["<scoped database>"], "format": "gsf"}`. An empty database list exports every catalog database; avoid that unless a full export is intentional.
2. Require `modelInterchange:export`; preserve the exact YAML, response headers, scope, timestamp, and SHA-256 as the rollback artifact.
3. Parse the native document and validate its two layers before editing:
   - `data_layer.databases`, `foreign_keys`, and `joins`;
   - `semantic_layer.terms`, `semantic_fks`, grouped `sql_attributes`, and `custom_analyses`.
4. Preserve catalog database/schema/table/column IDs. Structural references are ID-based, not name-based. Connection startup may already have catalogued a new source: generated import IDs are not those live IDs. Export first, require exact physical populations/types/key membership, and record the ID mapping; never assume native import upserts by natural name.
5. Keep source key order and native export order intact. Compare key membership where that is the declared gate; do not generalize this to ordered SQL-reference lists. Independently verify physical flags such as uniqueness after import—replacement semantics may skip existing physical metadata. Do not drop a failing property from the validator. An explicitly authorized isolated internal-DAL workaround, if used, needs source-row proof, exact scope, a recorded diff, restart/read-back checks and separate repair credit; it is not a public API or production promotion path.

### Supported native edits

- **Split a merged concept:** replace the old `semantic_layer.terms[]` entry with two or more terms carrying new stable IDs; partition `represents` table IDs and `columns_attributes` according to the distinct business populations. Reassign each affected SQL attribute's `term_id`, and update any `semantic_fks[].column_attribute_id` that targeted a moved attribute. Do not duplicate an attribute across terms merely to make retrieval pass.
- **Change represented tables:** edit a term's `represents` list using table IDs present in the scoped `data_layer`. Keep only tables that truly share the term's entity/population semantics. On replacement import, the payload is authoritative for in-scope term↔table links; out-of-scope shared-term links require a broader safe scope and must not be dropped accidentally.
- **Remove a semantic FK:** remove the exact `{column_attribute_id, column_id}` pair from `semantic_layer.semantic_fks`.
- **Repoint a semantic FK:** replace the pair with the intended attribute/column IDs after verifying type, key cardinality, direction, and represented-table path. A semantic FK is not justified by matching names alone.

After a split, search all `sql_attributes`, `custom_analyses`, semantic FKs, and downstream roundtrip manifests for references to the old term/attribute IDs. Emit an explicit old→new ID migration map.

### Import safely

1. Import only into a disposable or isolated GSF sandbox first using multipart POST `/api/model/import?replace=true&embed=true` with the edited YAML file. This requires `modelInterchange:import` and can replace existing data.
2. `replace=true` makes the scoped payload authoritative for replace-aware semantics. Scope must include every represented table needed to delete an old merged term; a term shared with an out-of-scope database is intentionally retained.
3. The backend applies a validated document in one transaction, so a mid-import failure should leave no partial model. Still preserve the response `success` and `summary` and independently export again.
4. Re-export (`re-export`) the same scope and compare normalized structure by IDs. Verify old merged terms are absent, new terms have the intended represented tables/attributes, and removed/repointed semantic FK pairs have exactly the intended cardinality.
5. **Current-version caution:** Do not assume replace=true removes an omitted semantic FK; never assume omission deleted a link merely because `replace=true` was sent. The pinned implementation must be regression-tested for semantic-FK removal/repointing; if the post-import export retains the old pair, classify a GSF product/import issue and do not promote or use direct database surgery.
6. Compile/re-embed, then run term search, answerability, generated-SQL, and deterministic Q&A probes for both sides of every split and join change.
7. Promote the same reviewed YAML through the authorized environment path; rollback by importing the hashed pre-edit export, then repeat compilation and probes.

### Ontology-edit gates

Fail the edit when IDs are dangling, a column attribute references a column outside the document without an intentional scoped exception, a split leaves ambiguous duplicate populations, represented-table changes break approved joins, semantic FK direction/cardinality is unproven, post-import normalized diff differs from the patch plan, or any pre-existing certified Q&A regression fails.

## 4. Choose an honest writeback mode

### A. Run receipt only

Store the result in the evaluation artifact repository. This is the default when there is no approved source writer or `analysis:manage` permission. It is not ontology writeback.

### B. Governed result table plus GSF ingestion

For reusable row-level results:

1. write to a dedicated governed result schema/table using an approved database identity—not through read-only MCP;
2. use append-only run partitions or a transactional staging/swap pattern;
3. independently verify row count, keys, hashes, units, status, and no duplicate `(run_id, result_id)`;
4. ingest/refresh that table in an isolated GSF catalog first;
5. map terms/attributes and joins back to the original entity business keys;
6. when generic result tables use polymorphic text keys, publish a typed normalized projection with compatible key types and physical/semantic foreign keys. Matching strings alone did not create the observed-record-to-membership semantic relationship in the isolated entity demo;
7. store explicit decision-run → graph/model-run lineage and a complete membership set per scenario. A single changed edge is not a substitute for the full scenario mapping needed by downstream joins;
8. compile and run answerability plus deterministic Q&A probes before promotion;
9. keep run-level objectives and totals at one-row-per-run grain. A join to selections multiplies those values; never sum them after the join. Filter every material scenario explicitly even when only one run currently exists.

Do not add employee identifiers, predictions, or decisions to GSF merely because the database accepts the write. Governance approval precedes ingestion.

### C. GSF CustomAnalysis

For reusable SQL over already governed and catalogued tables, validate then create a CustomAnalysis through the public API. The documented create body is `{name, description, sql}`; validate with `/api/custom-analyses/validate` before POST `/api/custom-analyses`. SQL must reference recognized catalog tables or creation returns 422. Names and SQL are unique; conflicts return 409. This requires `analysis:manage`, while listing requires `analysis:read`.

A CustomAnalysis stores reusable SQL semantics, not arbitrary computed row payloads. Materialize external results to an approved table first if SQL must query them.

### D. GSF PqlAnalysis

For an approved Kumo query definition, create a PqlAnalysis with `{name, description, pql}` through `/api/pql-analyses`; it also requires `analysis:manage`. This publishes the PQL definition and retrieval embedding, not prediction rows. Store keyed prediction outputs separately under mode B when durable results are required.

Conversation persistence and chart bubbles are not ontology publication. They retain a Q&A turn for that conversation only.

## 5. Validate the roundtrip

After writeback, ask questions that prove:

1. the result joins to the intended business entity by stable key;
2. evidence class and run/version are visible;
3. units and as-of/horizon survive;
4. superseded or invalid runs are excluded by the published analysis;
5. aggregate totals match the external receipt;
6. observed, predicted, structural, and recommended language remains distinct;
7. generated SQL/result correctness and user-facing answer quality are graded separately. A response that describes columns without stating returned values is not decision-usable merely because SQL passes.

Run at least one negative probe: unknown run, missing entity, invalid status, stale snapshot, or ambiguous metric. Fail closed rather than falling back to the latest row implicitly.

## 6. Promotion and rollback

Promote only an immutable run with passing external oracle, GSF answerability, generated-SQL inspection, and result parity. Retain staging table/analysis IDs and a rollback procedure. Updating a CustomAnalysis or PqlAnalysis is replacement by ID; deletion removes its semantic artifact, but source result retention follows the governed database policy.

## Required receipt

Capture the read-side semantic manifest, reasoner execution receipt, write identity class, destination table and/or analysis ID, request payload hash, permission result, row/key/hash verification, ingestion/compile identity, post-write Q&A SQL/rows, and rollback target. Never capture tokens or database passwords.

## Fail closed

- Read-only MCP session: do not attempt semantic writes.
- No stable entity key or ontology revision: do not execute a roundtrip.
- Failed/partial reasoner status: preserve receipt but do not publish as valid.
- No approved writer or governance boundary: retain local artifacts only.
- CustomAnalysis/PqlAnalysis permission denial: report it; do not bypass the public API.
- Post-write Q&A mismatch: quarantine the run and leave the prior published version active.
