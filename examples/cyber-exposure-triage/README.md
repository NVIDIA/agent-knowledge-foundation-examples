# Cyber exposure triage

**The decision.** An agency's cyber team has about 400,000 open scanner findings on about 50,000 assets (the `large` preset,
which carries every agent study and the main GPU result; `medium`, about 40,000 findings on 5,000 assets, is a point on the GPU
scaling curve, and `small` is for tests, smoke runs and the laptop demo). Which assets must be remediated now, which can be
scheduled, which findings are false positives, and is any vulnerable asset already being exploited? An agent answers 19 fixed
questions over a synthetic estate (CMDB, scans, network, internal documents, 30 days of OCSF-shaped telemetry) and real public
snapshots (CISA KEV, FIRST EPSS, NVD, CISA Vulnrichment, BOD 26-04 and its implementation guidance, the revoked BOD 22-01, NIST
SP 800-40 Rev. 4). Every "urgent" claim carries a five-check evidence chain, and the final output is a remediation proposal
marked `PROPOSED_FOR_REVIEW`.

**What is planted.** One asset clears every check and shows post-exploitation activity in the telemetry (a child process under
the exposed service, beaconing, lateral authentication), so prioritization turns into an investigation with a timeline and a
blast radius. Around it sit decoys that each fail exactly one check: a CVSS 10.0 host nobody can reach; a golden-image build
with the fix backported, which the scanner misreads from the version string; a bulletin revision that a later one superseded; a
compensating control that exists only in a memo; an exception that a later memo revoked; the agency's own authorized scanner
hitting exploit paths; an IP reassigned mid-window, so attempts land on the wrong asset if the join ignores lease times; retired
assets still appearing in scans; a high-EPSS CVE on an asset with no path; recent KEV entries whose due dates have not passed;
and one recent KEV entry on a publicly exposed kiosk that BOD 26-04 Table 1 makes overdue although the catalog due date is still
ahead. The remediation deadlines follow BOD 26-04, which revoked BOD 22-01 on 2026-06-10: Table 1 sets them per host from public
exposure, KEV status and CISA's automatable and technical-impact values. The revoked BOD 22-01 stays in the corpus as the
superseded directive, so an answer from memory (a flat 14 days, or six months for older CVEs) is wrong. Which asset ids play
which role changes with the seed, and the definitions the checks depend on (high-value asset, open finding, internet-facing and
so publicly exposed for BOD 26-04, authorized scanner, rule evaluation) exist only in the generated SOP documents. A good answer
lists the urgent assets, escalates the compromised one and explains each exclusion.

| Check | Question | Evidence sources | Decoy it removes |
| --- | --- | --- | --- |
| Affected | Do the latest internal bulletins and golden-image release notes say this build is vulnerable? | documents (retrieval) | version-string match on a backported build; superseded bulletin revision |
| Exploited in the wild | Is the CVE in the KEV snapshot; what does EPSS say? | public snapshots | CVSS 10.0 with no known exploitation |
| Reachable | Is there a path from the internet to a high-value asset (HVA)? | firewall rules, segments, interfaces, trust edges (graph) | CVSS 10.0 on an isolated lab host |
| Mitigated | Is a compensating control or unexpired exception in force at the as-of time? | controls table, exception memos | a control recorded only in a memo; an exception that expired |
| Exploited here | Do the 30 days of telemetry show attempts or post-exploitation activity? | OCSF-shaped telemetry (dataframes) | the agency's authorized scanner hitting exploit paths |

## How the pieces fit

| Question group | Runtime |
| --- | --- |
| Exposure: open KEV findings, affected or not, mitigated, overdue | SQL and pandas over `data/db/estate.sqlite` (cuDF through `cudf.pandas` on GPU), with the KEV and EPSS snapshots |
| Network: internet reachability, hops to a high-value asset, chokepoint rule, blast radius | a graph over segments, interfaces, in-force firewall rules and trust edges: NetworkX on CPU, nx-cugraph on GPU |
| Documents: bulletins, release notes, memos, SOP definitions, BOD 26-04 Table 1 | `utilities/retrieve.py` (Nemotron embed and rerank) with document and chunk citations; grep or BM25 when retrieval is off |
| Telemetry: exploit attempts, compromise, intrusion timeline | pandas or `cudf.pandas` over one day partition at a time, attributed to assets by the lease in force at the event time |
| Ontology: the three "Using the Auto Ontology semantic layer" questions | `utilities/ontology_qa.py` against a deployment that ingested the database; the agent's own SQL over the schema when the arm is off |
| Public: KEV membership and due dates, EPSS, CISA Vulnrichment (automatable, technical impact) | the snapshots in `data/public/` |

`PROMPT.md` carries the questions, the answer format and the rules; `RUNTIMES.md` says which of these the run has. The agent
writes its own short scripts and records the backend behind every output.

## Data and public sources

`generate_data.py --preset small|medium|large --seed S --out OUT` writes the estate as SQLite and CSV, the documents with their
manifest, the telemetry as Parquet partitioned by day, and the public snapshots; the same preset and seed give identical bytes.
`data/README.md` is the data dictionary and lists the preset sizes. Everything is synthetic except `data/public/`, and no
synthetic text is attributed to a real vendor. Generated telemetry is never committed.

| File in `data/public/` | Source | Terms |
| --- | --- | --- |
| `kev-snapshot.json` | CISA Known Exploited Vulnerabilities catalog | CC0 1.0 per the CISA KEV license notice (U.S. government work) |
| `epss-snapshot.csv` | FIRST EPSS API, score and percentile at the snapshot date | FIRST data, free of charge; attribution requested, and the sentence FIRST asks for is recorded in `SOURCES.json` |
| `nvd.json` | NVD CVE API 2.0, trimmed records keyed by CVE id | NVD terms of use; this product uses the NVD API but is not endorsed or certified by the NVD |
| `bod-26-04.md` | CISA BOD 26-04, "Prioritizing Security Updates Based on Risk" (issued 2026-06-10). Table 1 is published only as an image; the file carries a transcription, and the maintainers' fetcher fails if the image's sha256 changes | U.S. government work |
| `bod-26-04-guidance-excerpts.md` | CISA's BOD 26-04 implementation guidance: the answers on public exposure, missing data, technical impact, automatable and which due date applies | U.S. government work |
| `bod-22-01.md` | CISA BOD 22-01, revoked by BOD 26-04 and kept as the superseded directive | U.S. government work |
| `vulnrichment.csv` | CISA's SSVC decision points (exploitation, automatable, technical impact) from the CISA-ADP container of each catalog CVE's record, read through the CVE Services API; one non-KEV CVE has none, which the guidance treats as not automatable with total impact | CVE Program terms of use; the CISA-ADP content is a U.S. government work |
| `nist-sp-800-40r4-excerpts.md` | NIST SP 800-40 Rev. 4, section excerpts | U.S. government work |
| `cve-catalog.json`, `SOURCES.json` | derived by the fetcher (`evals/cyber-exposure-triage/fetch_public.py`, for maintainers): the CVE catalog with indicator patterns and their public sources; URL, pull date, sha256 and license per file | inherit the above |

The telemetry holds indicator patterns only (URL paths, user agents, process names, domains), never payloads.

## Run it

> **NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

You need Python 3.12, a coding agent and one [build.nvidia.com](https://build.nvidia.com) key in `NVIDIA_API_KEY`. From the
repository root:

```bash
pip install -r examples/cyber-exposure-triage/utilities/requirements.txt
python3.12 examples/cyber-exposure-triage/generate_data.py --preset small --seed 7 --out ~/cy-runs/cy-7
python3.12 examples/cyber-exposure-triage/prepare_run.py ~/cy-runs/cy-7 --run ~/cy-runs/r1
```

`prepare_run.py` builds the run in its own directory outside this repository (it warns if you pick one inside: the agent works in
place and could read the eval kit), with the data, the prompt, the utilities and the skills in `.agents/skills/`, where your harness
finds them. Open `~/cy-runs/r1` in your coding harness (Claude Code, Codex, Pi, Cursor or any other) and send the one instruction
`prepare_run.py` prints: "Read PROMPT.md and RUNTIMES.md in this directory, then complete the task. Work only in this directory."
The harness brings the agent model. In a harness that accepts an OpenAI-compatible endpoint, the same key serves Nemotron 3.5 Super VL
(`models.json`); otherwise the harness's own model runs and the key still covers retrieval. Answers land in `~/cy-runs/r1/answers/`.

A run is long: on the small preset the recorded run took 22 minutes, 47 model calls and 4.7M tokens, most of them cached context.
Shared endpoints rate-limit runs like that (HTTP 429), so give your harness a patient retry policy; the eval kit's Pi retries 12 times
from a 5 s base up to 120 s (`evals/cyber-exposure-triage/sandbox/pi/settings.json`). The Nemotron arm finished a large-preset
run (52 minutes, 177 calls), but 11 of its 19 answer
files were not JSON objects and none of the other eight passed (see below).

The generator also writes an evaluator-only sibling directory beside `~/cy-runs/cy-7`; `prepare_run.py` never copies it, and the
agent must never see it. Auto Ontology and the GPU are optional: `--arms ontology=auto_ontology,gpu=gpu` lists them in `RUNTIMES.md`
when you have a deployment or a GPU host (an arm you leave out keeps its default, `retrieval=nemotron,ontology=schema,gpu=cpu`).
`retrieval=bm25` runs without the key's retrieval, and the agent searches the documents itself; `retrieval=none` leaves every
document out of the run, SOPs and BOD text included, so the questions that need them cannot be answered.
`RUNBOOK.md` has every command.

## Measure it

Run it as a demo, then score the same run in eval mode. The [eval kit](../../evals/cyber-exposure-triage/README.md) scores a run's
answers against the evaluator-only directory and compares arms (retrieval, ontology, GPU, agent model). It holds the harness fixed for
those comparisons: every eval run is Pi under NeMo Relay inside an OpenShell sandbox whose network policy drops the endpoints of
switched-off arms, so an arm that is off is unreachable, not merely unlisted. You can still grade a run from your own harness with
`grade.py --demo`; it is then reported as a demo, not a sandboxed eval.

What has run, one run per arm, so these are observations, not rates: on the large preset all six arms completed. With the frontier
model, 12 or 13 of 15 deterministic tasks pass in every configuration that could read the documents (12 of 14 without
them, 1 blocked), and in every run that could read them the urgent set is exact (precision and recall 1.00) and all four
rubric tasks pass a separate judge model; without documents one urgent asset is missed and the remediation proposal fails
the judge. Nemotron retrieval, the agent's own keyword search and
no documents at all land within one task of each other; Auto Ontology answers the two graded ontology questions correctly, as does
hand-written SQL over the schema; the GPU arm ran cuDF on the L40S and graded 13 of 15 (the base run 12 of 15) but hit the one-hour budget; the
Nemotron 3.5 Super VL agent completed but wrote eleven answer files that were not JSON objects, and none of the eight that
could be graded or judged passes. The GPU
benchmark, outside the agent, runs the analysis 8.8× faster at the large preset with the same results. Details and the per-arm table:
[`evals/RESULTS.md`](../../evals/RESULTS.md) and the [eval kit's results](../../evals/cyber-exposure-triage/README.md#results).

## Related work

The NVIDIA AI Blueprint [Vulnerability Analysis for Container
Security](https://build.nvidia.com/nvidia/vulnerability-analysis-for-container-security)
([code](https://github.com/NVIDIA-AI-Blueprints/vulnerability-analysis), Apache-2.0) decides per container whether a CVE is
exploitable and emits VEX status; this example works at estate level (which assets, reachable from where, mitigated by what,
exploited or not) and cites the blueprint as the complementary layer rather than rebuilding it. CrowdStrike's
exposure-management agents on Nemotron and the Splunk/Cisco open-model SOC work are reference points for field teams reusing the
pattern; their published numbers are theirs and are not repeated here. Telemetry columns follow OCSF class and attribute names.

## Files

`PROMPT.md` (the 19 questions, rules, answer format), `RUNTIMES.md` (template: which runtimes the run may use), `RUNBOOK.md`
(every command), `.env.example` (variable names), `models.json` (models and endpoints), `questions.json` (ids and texts),
`generate_data.py`, `prepare_run.py`, `utilities/` (schema, database build, retrieval, ontology and GPU clients, and
`check_answers.py`, the answer-form check), `ontology/` (the intended semantic model), `receipts/` (the live retrieval
check), `data/` (dictionary and public snapshots).

The data is synthetic. Results are proposals for human review, marked `PROPOSED_FOR_REVIEW`; no containment, patching or
ticketing happens. No analyst-time savings are claimed: that needs a partner study, and none exists.
