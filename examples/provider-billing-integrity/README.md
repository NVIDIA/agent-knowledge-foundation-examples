# Provider billing integrity

**The decision.** A program-integrity team reviews payments to 80 synthetic providers. Which providers should be referred for investigation, which other providers are tied to them, and what policy supports acting? The example joins three kinds of evidence: **payments** (about 5,800 claims), **related entities** (shared addresses, bank accounts and owners) and **policy text** (four sections of 42 CFR, fetched from the eCFR).

**What is planted.** A six-provider ring (P001-P006) shares one bank account and one owner across two addresses and bills about 81% of office visits at the top level (against 9% for everyone else) at far above-peer volume. Three decoys look similar on one axis only: a group practice (P010-P012) that shares an address and bank account but bills normally, a high-volume specialist (P020) with a normal code mix, and two providers (P030, P031) who share a building. A good answer refers the ring and explains why the decoys are not referred.

## How the pieces fit

| Question | Tool |
|---|---|
| Who is risky now? | `integrity_tool.py scan`, a transparent rule baseline on CPU |
| Who is likely to be audited in the next 90 days? | **Kumo**, the hosted `nvidia/kumo-relational` model on build.nvidia.com, through `kumo_predict.py` |
| Who is connected? | `integrity_tool.py related` and `cluster-exposure` (transitive closure over shared address, bank account, owner) |
| What do the tables mean? | **Auto Ontology**: a semantic layer over the provider-billing database (terms, relationships, measures with explicit as-of dates), queried with grounded text-to-SQL. `ontology/semantic-model.json` is the intended meaning and `ontology_qa.py` asks a deployment |
| Same answers on the GPU? (optional) | `integrity_gpu.py`: **cuDF** for the baseline and **cuGraph** (nx-cugraph) for connected components and betweenness centrality, checked against the CPU tools by `parity` |
| What does policy say? | `retrieve.py`: Nemotron embed and rerank over `data/documents/` |

Kumo's PQL is `PREDICT COUNT(audit_findings.*, 0, 90, days) > 0 FOR EACH providers.provider_id`, anchored at 2026-06-30 over `providers`, `addresses`, `claims` and `audit_findings`, all cut at the anchor. One `NVIDIA_API_KEY` covers Kumo, embed and rerank.

## Data

`data/`: `providers.csv` (specialty, state, address, bank account, owner), `claims.csv` (provider, beneficiary, date, procedure code, paid USD), `addresses.csv`, `bank_accounts.csv`, `beneficiaries.csv`, `audit_findings.csv` (the Kumo label), and `documents/` (policy text with `manifest.json`). All records are synthetic and deterministic (`utilities/generate_data.py`, seed 7); the policy text is real, public-domain regulation.

## What was run

Receipts hold the detail; the summary is short. The hosted Kumo model (HTTP 200, 80 providers, 2.6 s, `receipts/kumo-risk.json`) ranked the six ring providers highest (0.03 to 0.05) and the high-volume decoy P020 seventh (0.02); the rule baseline gives the same top six. With eleven findings this shows the pipeline works, not that Kumo is accurate on real programs. Retrieval returned 42 CFR 455.23 passages (`receipts/policy-retrieval.json`). On an H100 the optional GPU path matched the CPU tools exactly (`receipts/gpu-parity.json`) and cuGraph showed bank account B901 and owner O901 as the hubs holding the ring together; it is slower at 80 providers and faster from about 10,000 (see the [eval kit](../../evals/provider-billing-integrity/README.md)).

## Auto Ontology layer

Auto Ontology ingests the SQLite from `utilities/build_database.py` and builds its own glossary. `ontology/semantic-model.json` is the meaning an analyst intends (six terms, five relationships, four measures with as-of dates, five questions with gold SQL and expected rows, one deliberately unanswerable), checked offline by `utilities/check_ontology.py`. On a live isolated instance (2026-11-05) the database ingested, compiled and produced the same six terms. Four of the five model questions were then asked (`receipts/ontology-*.json`, graded with `ontology_qa.py --grade`): three matched their expected rows (same bank account as P001, cluster paid total, 90-day findings), and one fell for its trap: P037's top-level visit share came back 0.027 (all claims as the denominator) instead of 0.071 (office visits only), because Auto Ontology compiled from the data alone does not know that definition. The unanswerable "which providers committed fraud?" was answered with providers that have audit findings as a "proxy", not declined. An earlier attempt had three of these return HTTP 500 when the hosted reasoning model timed out; the retry later the same day completed. Each is one run, so read them as observations, not rates. `RUNBOOK.md` has the rules before connecting a shared deployment.

## Run it

> **NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

`PROMPT.md` is the agent prompt (questions, answer format, rules) and `RUNBOOK.md` the commands. Run it as a demo, then grade the
same run in eval mode against the eval kit's reference answers (`tasks.json`). The run gets its own directory outside
this repository, so the agent never sees them. From this folder:

```bash
R=~/pb-runs/demo && mkdir -p $R/answers $R/receipts
cp -R PROMPT.md RUNBOOK.md models.json data utilities ontology $R/   # not receipts/: the run makes its own
python3 ../../scripts/install_skills.py $R/.agents/skills
```

Then start your agent in `$R` with: "Read PROMPT.md in this directory and answer every question as it says; RUNBOOK.md
has the commands. Work only in this directory." Grade it from the repository root with
`python3 evals/provider-billing-integrity/grade.py ~/pb-runs/demo ~/pb-runs/demo-eval`. To measure retrieval, ontology and
GPU uplift, see the [eval kit](../../evals/provider-billing-integrity/README.md).

## Files

`PROMPT.md` (the 22 questions), `RUNBOOK.md`, `models.json` (models and endpoints), `utilities/`, `receipts/`, `ontology/`, `data/`.
