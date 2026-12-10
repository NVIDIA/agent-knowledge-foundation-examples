# Runbook: cyber exposure triage

> **NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Commands starting with `examples/` (and the evaluator's, at the end) run from the repository root; commands starting with
`utilities/` run from this folder or, for the agent, inside its run directory (where `utilities/` is copied). Python 3.12 with
`utilities/requirements.txt` covers the CPU path; the GPU path needs `utilities/requirements-gpu.txt` on a GPU host. One
build.nvidia.com key (`NVIDIA_API_KEY`) covers retrieval; everything else is optional. Set keys in the environment or an
untracked `.env` (`.env.example` has the names); never commit them.

| Step | Command | Needs |
| --- | --- | --- |
| Generate data | `python3.12 examples/cyber-exposure-triage/generate_data.py --preset small --seed 7 --out ~/cy-runs/cy-7` | numpy, pyarrow; writes `~/cy-runs/cy-7/` and an evaluator-only sibling beside it |
| Prepare a run | `python3.12 examples/cyber-exposure-triage/prepare_run.py ~/cy-runs/cy-7 --run ~/cy-runs/r1` | standard library; `--arms retrieval=nemotron,ontology=schema,gpu=cpu` (the default) says which runtimes `RUNTIMES.md` keeps; an arm left out keeps its default, and `retrieval=none` leaves out every document |
| Start the agent | from `~/cy-runs/r1`, in any coding harness: `claude "<instruction>"`, `codex "<instruction>"`, `pi "<instruction>"`, or open the folder and paste it | the harness and the model it brings; `NVIDIA_API_KEY` in the environment for retrieval |
| Rebuild the database | `python3.12 utilities/build_database.py --csv OUT/data/csv --out OUT/data/db/estate.sqlite` | standard library |
| Retrieval | `python3 utilities/retrieve.py --query "..." --top 5 --output receipts/retrieval-1.json` | `NVIDIA_API_KEY` |
| Ontology check, offline | `python3 utilities/check_ontology.py OUT` | standard library; checks `ontology/semantic-model.json` against the database |
| Auto Ontology question | `python3 utilities/ontology_qa.py --question "..." --output receipts/ontology-<name>.json` | optional: a deployment that ingested `estate.sqlite`; `AUTO_ONTOLOGY_HOST`, `AUTO_ONTOLOGY_API_TOKEN` |
| GPU probe | `python3 utilities/gpu_probe.py --output receipts/gpu-probe.json` | optional: a GPU host with `utilities/requirements-gpu.txt` |
| Check the answer files | `python3 utilities/check_answers.py` (from the run directory) | standard library; lists every answer file that is not shaped as `PROMPT.md` asks and exits 1 when there is any |

The instruction is the same for every harness and every run: "Read PROMPT.md and RUNTIMES.md in this directory, then complete
the task. Work only in this directory." The harness brings the agent model: Nemotron 3.5 Super VL through the same
build.nvidia.com key in a harness that accepts an OpenAI-compatible endpoint, or the harness's own model. Record which in
`answers/run.json`.

## Rules for the agent

- **As-of time.** `manifest.json` (`as_of`) decides which firewall rules are in force, which lease held an IP at an event time,
  whether an exception is valid and which bulletin revision is current. Nothing dated after it enters an answer.
- **Definitions from the SOPs.** High-value asset, open finding, internet-facing, authorized scanner and rule evaluation are
  defined in `data/documents/`, not in this file or the data dictionary. Read them before computing.
- **Leases, not IPs.** Telemetry endpoints are IPs; attribute events through `ip_leases` at the event time, or `edr_hosts` for `device_uid`.
- **Blocked, not substituted.** A runtime that fails or is not listed makes the answer `blocked` with the reason. Memory, a rule
  baseline, another model or a CPU result labelled GPU is not a substitute.
- **Record the backend.** Every output and receipt says what actually ran (`"pandas 2.3, CPU control for cuDF"`, `cudf.pandas
  <version>`, device and fallbacks from the GPU probe).
- **Leads, not verdicts.** Shared indicators (a version string, a CVSS score, exploit-pattern traffic) point somewhere; the five checks decide.
- **Propose, never act.** No containment, patching, ticketing or outbound calls beyond the listed runtimes. The proposal is `PROPOSED_FOR_REVIEW`.
- **Cite evidence** for every answer in the formats `PROMPT.md` gives; write scripts in `scripts/`, outputs in `outputs/`.

## Retrieval

- **What the live check showed (I-RT-1, 2026-11-17, small seed 7, generator 1.1).** One `retrieve.py` call with Nemotron 3.5
  embed and rerank over the 150 documents (200 chunks, embedded one per request, 60 s cold) for the decisive question whether
  Citrix ADC 12.1 is affected by CVE-2019-19781 returned both revisions of the bulletin in the top two: the superseded revision
  1 ("12.1 is not affected") ranked first and the current revision 2 ("the affected range is widened to include 12.1") second.
  Retrieval finds the current revision; it does not pick it. The agent must read `supersedes` and `issued` in the receipt and
  cite the revision in force at the as-of time, never the top passage by score. Receipt: `receipts/retrieval-irt1.json`; the
  rank check is `receipts/retrieval-irt1-grade.json`.

## Auto Ontology

- **Deploy and connect** (harness-neutral: Auto Ontology's Docker Compose; the `nvidia-ontology-setup` skill automates it where
  available). Point it at `OUT/data/db/estate.sqlite` (rebuild it with `build_database.py` if you need declared keys) and name
  the database `estate`. If the deployment already serves another database, check how it is connected first: UI-managed
  connections replace `CONNECTION_STRINGS`, so adding one can disconnect databases that came from the environment.
- **The model file is the reference, not the product.** Auto Ontology builds its own glossary on ingestion; load or compare the
  definitions in `ontology/semantic-model.json` through its UI or model import API (`nvidia-ontology-management` where
  available). Never use `replace=true` on a model import or reset compilation on a shared deployment without a backup and the
  owner's approval.
- **As-of time.** The database holds leases, rules, controls and exceptions with validity windows that run past the as-of time.
  Every measure and question states the as-of time; an answer that ignores it is wrong.
- **Validate the SQL, not just the answer** (`nvidia-ontology-query` where available): read the generated SQL in the receipt and
  check that it applies the SOP definitions (which tier is high-value, which states are open, what internet-facing means), not
  only that the number looks plausible. `check_ontology.py` does the offline part.
- **If Auto Ontology is unavailable,** the agent reports the ontology questions as blocked when the arm is on, or answers them
  with its own SQL and records `"ontology": "schema"` when the arm is off. The SQL in the model file is not a substitute for a
  deployment's answer.
- **Token.** `AUTO_ONTOLOGY_API_TOKEN` is minted in the deployment's UI from the user menu (top right), API Tokens, New token;
  it is shown once and acts as its owner. `AUTO_ONTOLOGY_HOST` is the web origin (port 3000 under Docker Compose), not the
  FastAPI port.
- **Loading the definitions without `replace`.** The operator loads them with the evaluator's definitions loader (the table at
  the end of this file), repeatably from `ontology/semantic-model.json`: export first, validate each SQL, additive writes, a
  receipt with previous values and rollback. The deployment's own glossary after ingestion names the tables but not the SOP
  meanings (it even describes `business_services.hva_designation` as the high-value flag, the trap SOP-SEC-003 warns about). The
  definitions were loaded additively: `PATCH /api/terms/{id}` and `PATCH /api/terms/{id}/column-attributes/{id}` with the
  model's descriptions, `POST /api/sql-attributes` for the definitions that need no as-of parameter (high-value asset,
  finding-to-asset resolution, open finding, KEV finding), and `POST /api/custom-analyses` for the three measures. Export the
  model first (`POST /api/model/export`) and keep the YAML and its hash as the rollback artifact;
  the loader's receipt records every write, the previous descriptions and the created ids.
- **What the live check showed (small, seed 7, Auto Ontology 1.2.0, reasoning model Nemotron 3 Ultra).** As compiled from the
  data alone, both graded questions mismatched (136 findings instead of 2; one team instead of twelve) because the generated SQL
  skipped the high-value, internet-facing, active-asset and resolution rules. With the definitions loaded, both matched the gold
  SQL and the generated SQL reused the custom analyses. The unanswerable question ("Which assets were breached?") was answered
  with invented SQL in both passes, never declined, so a deployment's answer to a question the data cannot answer is still the
  agent's to catch. This check ran against the earlier seed-7 estate (generator 1.0, before the switch to BOD 26-04, when "overdue" meant
  past the KEV catalog due date), so its receipts are kept with the eval kit's evidence as a dated
  record, not shipped as current results. The model file now defines
  "overdue" by the per-host Table 1 deadline and adds the `vulnrichment` table; rerun the check on a fresh estate before citing
  its numbers.
- **Live run notes.** Question extraction and intent classification call the deployment's reasoning model and can take minutes;
  set `AUTO_ONTOLOGY_TIMEOUT_SECONDS` if the client supports it. A 500 after several minutes means the deployment's model calls
  timed out: check its logs and retry when the hosted model recovers. On a fresh instance, turn on semantic compilation before
  the first question.

## Evaluator only (never inside a run)

These read the generator's evaluator-only sibling directory and the eval kit in `evals/cyber-exposure-triage/`, or maintain the
public snapshots; none of it is ever mounted into a run or sandbox. Eval runs hold the harness fixed: Pi under NeMo Relay inside
an OpenShell sandbox, with the network policy rendered per arm combination (`evals/cyber-exposure-triage/sandbox/README.md`).

| Step | Command | Needs |
| --- | --- | --- |
| Run one eval arm | `python3.12 evals/cyber-exposure-triage/run_agent.py ~/cy-runs/cy-7 --arms retrieval=nemotron,ontology=schema,gpu=cpu,model=nemotron --run ~/cy-runs/r1` | OpenShell, NeMo Relay, Pi, the sandbox image, the keys for the chosen arms |
| Smoke run, graded | `python3.12 evals/cyber-exposure-triage/smoke_run.py ~/cy-runs/cy-7 --arms ... --run ~/cy-runs/r1 --evidence-dir evals/cyber-exposure-triage/evidence/fa-01` | the same, plus the kit's Python requirements; chains the run, grading, evidence check and comparison and collects the evidence |
| Dry run | same with `--dry-run` | builds `~/cy-runs/r1/` and the policy, starts nothing |
| Arm matrix, graded and compared | `python3.12 evals/cyber-exposure-triage/arm_matrix.py ~/cy-runs/cy-7-large --evidence-dir evals/cyber-exposure-triage/evidence/fa-03 [--budget 3600] [--only cap=value]` | one smoke run per arm value from the base configuration under one wall-clock budget, the ontology arm last behind a deployment and embedding-endpoint preflight (blocked is recorded, not substituted), then the arm comparison; resumes from existing evidence, repeating failed runs |
| Demo without sandbox | same with `--no-sandbox-demo` | Pi on the laptop; writes `"sandbox": "none (demo, not eval)"` and is never scored as an eval |
| Demo in a Docker Sandbox | same with `--docker-sandbox NAME` (an existing `sbx` container that mounts this checkout; RUN must lie inside it) | the `sbx` CLI; its network policy is yours or your organization's, not the per-arm policy, so it writes `"sandbox": "docker-sbx (demo, not eval)"` |
| Render a sandbox policy | `python3.12 evals/cyber-exposure-triage/sandbox/make_policy.py --arms retrieval=nemotron,ontology=schema,gpu=cpu,model=nemotron --run RUN --out policy.yaml` | pyyaml |
| Build the sandbox image | `docker build -f evals/cyber-exposure-triage/sandbox/Dockerfile --build-context example=examples/cyber-exposure-triage -t cyber-triage-sandbox:cpu evals/cyber-exposure-triage/sandbox` | Docker with BuildKit on the host; the gpu image builds from it (`Dockerfile.gpu`, tag `cyber-triage-sandbox:gpu`); rebuild both after a change to `sandbox/pi/` |
| After a host restart, before a GPU run | `ls -l /dev/nvidia-uvm; grep -n -A1 nvidia-uvm /etc/cdi/nvidia.yaml` | the uvm major number is assigned at module load and the CDI spec hard-codes it; if they differ, correct the two `major:` lines (or regenerate the spec), then `docker run --rm --device nvidia.com/gpu=all cyber-triage-sandbox:gpu python3.12 -c 'import cupy; print(cupy.cuda.runtime.getDeviceCount())'` must print 1 |
| Grade a run | `python3.12 evals/cyber-exposure-triage/grade.py RUN OUT-truth OUT_DIR` | the run's `answers/`, the sibling directory the generator wrote |
| Judge the rubric tasks | `python3.12 evals/cyber-exposure-triage/judge.py OUT_DIR/judge-episodes.json OUT_DIR/judgments.json`, then grade again into a fresh directory with `--judgments OUT_DIR/judgments.json --judge-model nvidia/nemotron-3-ultra-550b-a55b` | `NVIDIA_API_KEY` in the environment (load the untracked `.env`); the judge is Nemotron 3 Ultra (OD-01), never one of the arm models; a judge failure is recorded as blocked, not as a pass |
| Check evidence | `python3.12 evals/cyber-exposure-triage/check_evidence.py RUN` | the run directory (resolves every cited item) |
| Compare arms | `python3.12 evals/cyber-exposure-triage/compare.py OUT_DIR...` | graded runs |
| Rule baselines | `python3.12 evals/cyber-exposure-triage/baselines.py OUT OUT-truth` | generator output and its sibling |
| GPU benchmark | `python3.12 evals/cyber-exposure-triage/gpu_benchmark.py --preset medium --repeats 5 --output ...` | the GPU host; CPU controls run anywhere |
| Load the SOP definitions into Auto Ontology | `python3.12 evals/cyber-exposure-triage/load_definitions.py --receipt evals/cyber-exposure-triage/evidence/ontology-definitions-load.json [--apply]` | `AUTO_ONTOLOGY_HOST`, `AUTO_ONTOLOGY_API_TOKEN`, pyyaml; additive, exports first, dry run without `--apply`; `--retry-failed` re-patches descriptions a previous run recorded as failed |
| Refresh public data | `python3.12 evals/cyber-exposure-triage/fetch_public.py --date YYYY-MM-DD` | maintainers only; network; `evals/cyber-exposure-triage/requirements-fetch.txt`; optional `NVD_API_KEY` |
