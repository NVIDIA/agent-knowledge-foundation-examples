# Ontology uplift: schema-only SQL vs Auto-Ontology

Builds an Auto-Ontology catalog of the example scenario, then asks the same questions two ways:
SQL written from the bare schema, and native Auto-Ontology text-to-SQL. Scoring is execution
match against evaluator-only gold SQL.

1. Source database: `python3.12 ontology/make_db.py <dir>/supply_mvp.sqlite`. Tables come from
   the example's `scenario.json` and the memory sequence's orders.
2. In an [`ontology-sql-eval`](https://github.com/NVIDIA/ontology-sql-eval) environment with
   Postgres/pgvector: copy `metadata.json` and `custom_analyses.json` to
   `datasets/supply_mvp/`. Set `CONNECTION_STRINGS=sqlite:///<dir>/supply_mvp.sqlite`, the
   `POSTGRES_*` variables and the models from the example's `models.json` (Auto-Ontology:
   `auto_ontology_env`). Then run `migrate_catalog.py`, `ingestion.ingest` and
   `ingestion.semantic --database-name supply_mvp`.
3. Compare: `compare.py [repeats]`, with `OSE=<ontology-sql-eval dir>` and optional
   `QIDS=6,7`. Its questions and gold SQL are in `evaluation.json`.

The same catalog serves the example's optional `AUTO_ONTOLOGY_DIR` runtime.
`custom_analyses.v1.json` is the earlier curation, kept to show the fix-and-re-measure loop.
Results: [`../evidence/native-ontology-sql/results.json`](../evidence/native-ontology-sql/results.json).
Next step: contribute `supply_mvp` as a dataset to `ontology-sql-eval`, which also gives this
comparison its Gym arms.
