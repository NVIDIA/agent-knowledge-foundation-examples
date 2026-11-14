# Runbook: provider billing integrity

All commands run from this folder; the agent prompt is `PROMPT.md`. Python 3.12 is needed only for Kumo and the optional GPU path (separate environments, `utilities/requirements.txt` and `requirements-gpu.txt`); the rest runs on any Python 3 with pandas.

| Step | Command | Needs |
|---|---|---|
| Skills | `python3 ../../scripts/install_skills.py RUN_DIR/.agents/skills` (or `--global`): Kumo, cuDF, cuGraph and Auto Ontology skills for the agent's harness | stdlib, git |
| Data | `python3 utilities/generate_data.py` (committed output; rerun to audit) | stdlib |
| Policy text | `python3 utilities/fetch_documents.py` (committed output; rerun to audit) | network |
| Rule baseline | `python3 utilities/integrity_tool.py scan --top 10` | pandas |
| Related entities | `python3 utilities/integrity_tool.py related P001` | pandas |
| Cluster exposure | `python3 utilities/integrity_tool.py cluster-exposure P001` | pandas |
| GPU baseline, optional | `python3 utilities/integrity_gpu.py scan` | Python 3.12, GPU, `utilities/requirements-gpu.txt` |
| GPU entity links, optional | `python3 utilities/integrity_gpu.py related P001` | same; cuGraph via nx-cugraph |
| CPU/GPU parity, optional | `python3 utilities/integrity_gpu.py parity --output receipts/gpu-parity.json` | same |
| Ontology database | `python3 utilities/build_database.py --out provider_billing.sqlite` | stdlib |
| Ontology model check, offline | `python3 utilities/check_ontology.py` | stdlib |
| Grounded question | `python3 utilities/ontology_qa.py --question-id cluster-paid --output receipts/ontology-cluster-paid.json` | a running Auto Ontology that ingested the database; `AUTO_ONTOLOGY_API_TOKEN` |
| Kumo ranking | `python3 utilities/kumo_predict.py --output receipts/kumo-risk.json` | Python 3.12, `kumo-relational-client[relational]==1.0.2`, `NVIDIA_API_KEY` |
| Policy evidence | `python3 utilities/retrieve.py --query "..." --top 5 --output receipts/policy-retrieval.json` | `NVIDIA_API_KEY` |

Set `NVIDIA_API_KEY` (a build.nvidia.com key) in the environment or an untracked `.env`; never commit it.

## Rules for the agent
- **Anchor 2026-06-30.** The prediction horizon is 90 days. No claim or finding dated after the anchor enters Kumo's graph or the baseline.
- **No fallback.** If Kumo fails, report the Kumo ranking as blocked; the baseline is a comparison, not a substitute.
- **Cite receipts.** Quote the receipt (model, endpoint, PQL, package version, probabilities) and the retrieved passages (document, chunk).
- **Link is not guilt.** Shared infrastructure is a lead. Check the billing behaviour before escalating; three decoys are planted.
- **No determinations.** Recommend referral or review; do not assert fraud or order a payment suspension.

## Auto Ontology
- **Deploy and connect** (harness-neutral: Auto Ontology's Docker Compose; the `nvidia-ontology-setup` skill automates it where available). Mount or point it at the SQLite built by `build_database.py` and name the database `provider_billing`. If the deployment already serves another database, check how it is connected first: UI-managed connections replace `CONNECTION_STRINGS`, so adding one can disconnect the databases that came from the environment.
- **The model file is the reference, not the product.** Auto Ontology builds its own glossary on ingestion; compare it with `ontology/semantic-model.json` and revise it through Auto Ontology's UI or model import API (`nvidia-ontology-management` where available). Never use `replace=true` on a model import or reset compilation on a shared deployment without a backup and the owner's approval.
- **As-of date.** The database holds claims and findings after 2026-06-30. Every measure and question states the as-of date; an answer that omits it is wrong (see the `trap` fields).
- **Validate the SQL, not just the answer** (`nvidia-ontology-query` where available): compare the returned SQL and rows with `gold_sql` and `expected_rows`. For `no-fraud-label`, the correct answer declines.
- **If Auto Ontology is unavailable,** report the ontology step as blocked. The SQL in the model file is not a substitute for a deployment's answer.
- **Live run notes.** Question extraction and intent classification call the reasoning model and can take minutes; set `AUTO_ONTOLOGY_TIMEOUT_SECONDS` (default 900). A 500 after about five minutes means the deployment's model calls timed out: check its logs for `llm_invoke ... timed out`, and retry when the hosted model recovers. On a fresh instance, turn on Settings -> Semantic Compilation (or `PUT /api/configurations/semantic-compilation {\"enabled\": true}`) before the first question, because the first compile is skipped while it is off. `python3 utilities/ontology_qa.py --grade RECEIPT` compares a receipt's executed rows with `expected_rows`; still read the generated SQL.
