# Sandbox: image, per-arm OpenShell policies, NeMo Relay config

> **NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

The sandbox image, policies and Relay config of the cyber-exposure-triage example.
Everything here was drafted from the public documentation because the runtime spike
is blocked on host access. Each section says what the docs verify and what is assumed.
Docs versions read on 2026-11-16: OpenShell "Latest (v0.1.8)", NeMo Relay "Latest (v0.11.1)"
with the CLI pinned to 0.11.0 as the Relay Pi quick start does.

## Layout

```text
sandbox/
  Dockerfile              CPU image: Python 3.12.16, Node 24.22.3, Pi 0.84.0, NeMo Relay 0.11.0, non-root user
  Dockerfile.gpu          the CPU image plus the example's utilities/requirements-gpu.txt (RAPIDS 26.06, the line the host venv proved); spike/sp04_gpu.py checks it in a --gpu sandbox
  make_policy.py          renders base + arm deltas into one OpenShell policy; importable API for the runner
  policies/base.yaml      base layer (read-only run, four writable dirs, no egress)
  policies/<arm>-<value>.yaml   nine deltas: retrieval-{none,bm25,nemotron}, ontology-{schema,auto_ontology},
                          gpu-{cpu,gpu}, model-{frontier,nemotron}
  policies/providers/     provider profiles for credential injection, one per credential with path rules (nvidia: NVIDIA_API_KEY, chat for the gateway plus embed
                          and rerank paths; inference-hub: FRONTIER_MODEL_API_KEY, frontier chat; auto-ontology; anthropic as the unused alternative)
  relay/config-*.toml     Relay CLI config per model arm: [agents.pi] and one [upstream] openai_base_url each (frontier: inference hub; nemotron: build.nvidia.com)
  relay/plugins.toml      observability plugin with the ATOF file sink, payload capture off
```

Inside the sandbox the run root is `/sandbox` (the OpenShell workspace) and the documents live at
`/sandbox-documents`, with `/sandbox/data/documents` a symlink created by the image. The split
exists because Landlock has no deny rules: a grant on a directory covers its whole hierarchy, so
the only way for a policy to withhold `data/documents` while granting the rest of the run is to
keep the documents under their own root. Under `retrieval=none` the runner uploads no documents
and the policy grants no access to that root, so the files are absent and unreadable.

## What the docs verify

OpenShell (all pages under `https://docs.nvidia.com/openshell/latest/`):

| Page | What it fixed here |
| --- | --- |
| `how-it-works/policies/schema.md` | (re-read 2026-11-19 against OpenShell 0.1.9: REST path rules are `rules: [- allow: {method, path}]` with optional `deny_rules: [- {method, path}]`; `access` and `rules` are exclusive; bare `- method/path` entries are rejected as an unknown field) `version: 1`; `filesystem_policy.include_workdir` (false when the section is present), `read_only`, `read_write` (absolute paths, no `..`, at most 256, `/` not writable); `landlock.compatibility` (`best_effort` or `hard_requirement`); `process.run_as_user`/`run_as_group` (root rejected); `network_policies.<rule>.{name,endpoints,binaries}` with endpoint `host`, `port`, `protocol` (`rest` ...), `enforcement` (`audit` default, `enforce`), `access` or `rules`/`deny_rules` with `method` and `path`; binaries as `{path: ...}`; unknown fields rejected; no GPU, mount or volume key |
| `how-it-works/policies/default-policy.md` | baseline paths (`/bin /usr /lib /proc /dev/urandom /etc /var/log` read-only, `/tmp /dev/null` read-write); all egress denied without rules; GPU and CA paths are runtime-only grants not shown by `openshell policy get` |
| `how-it-works/policies/network-rules.md` | one binary per rule when scopes differ; real executable path, not a symlink (interpreters such as Python must be listed); `*` within a segment, `**` across; `policy_denied` in enforce mode; review denials with `openshell logs <sandbox> --since 5m --source sandbox` and never with `--level warn` |
| `how-it-works/policies/manage-policies.md` | `openshell sandbox create --policy ./policy.yaml`; `OPENSHELL_SANDBOX_POLICY`; `/etc/openshell/policy.yaml` in the image; `openshell policy get <s> --base/--full`, `policy set --policy f --wait`, `policy update --rule-name ... --binary ... --add-endpoint host:443:read-only:rest:enforce` |
| `how-it-works/policies/advisor.md` and `about/run-your-first-agent.md` | `openshell rule get <sandbox> --status pending`, `rule approve --chunk-id`, `rule reject --chunk-id --reason`; drafts are proposed from blocked connections even with the advisor off; the advisor is off by default (`openshell settings set --global --key agent_policy_proposals_enabled --value true --yes`) |
| `how-it-works/providers/overview.md` and `providers/profiles.md` | credentials enter as opaque placeholders, resolved by the proxy only when network policy allows the binary and destination and the profile's endpoints bind the host; profile schema (`id`, `credentials[].{env_vars,auth_style,header_name}`, `discovery`, `endpoints`, `binaries`); provider rules appear as `_provider_<name>` in `policy get --full`; example profiles `nvidia` (`NVIDIA_API_KEY`, host `integrate.api.nvidia.com`) and `anthropic` (`ANTHROPIC_API_KEY`, `x-api-key`, host `api.anthropic.com`) read from the OpenShell repository `providers/` directory |
| `how-it-works/sandboxes/overview.md` and `sandboxes/runtimes.md` | `--gpu` requests one GPU (Docker/Podman via CDI, Kubernetes `nvidia.com/gpu`); `--upload src:dest` at create (not combinable with a trailing command), `openshell sandbox upload/download`, downloads limited to the working directory; image `USER` or UID 1000, `WORKDIR` becomes the workspace (`/sandbox` when unset); `openshell sandbox exec -n <s> -- cmd`; `openshell sandbox delete` purges injected credentials |
| `observability/logging.md` and `observability/accessing-logs.md` | denial line format `NET:OPEN [MED] DENIED /usr/bin/curl(64) -> host:443 [...]`, `HTTP:` lines for L7 denials, Landlock skips as `CONFIG:OTHER`; supervisor files `/var/log/openshell.YYYY-MM-DD.log` and `openshell-ocsf.*.jsonl` |
| `tutorials/run-pi-with-openrouter.md` | Pi image pattern (`node:24-bookworm-slim`, `npm install -g --ignore-scripts`, `fd` and `ripgrep`, `USER node`, `PI_CODING_AGENT_DIR`); the provider profile's `binaries` must name the real `node` path |
| `about/support-matrix.md` | Linux kernel with Landlock ABI 3 or newer (6.2+), Docker 28+, Podman 5.x |
| `how-it-works/inference.md` | the `openshell inference` commands were removed; base URLs are workload configuration, credentials come from profiles |

NeMo Relay (pages under `https://docs.nvidia.com/nemo/relay/latest/`):

| Page | What it fixed here |
| --- | --- |
| `getting-started/quick-start/pi.md` | `npm install --global @earendil-works/pi-coding-agent@0.84.0`; `curl ... install.sh \| NEMO_RELAY_VERSION=0.11.0 sh`; `nemo-relay install pi`; `nemo-relay doctor pi`; `nemo-relay --config "$PWD/config.toml" pi -- -p "..."`; `config.toml` with `[agents.pi] command = "pi"`; `plugins.toml` with `[policy]` strictness, observability `version = 4`, `enable_full_payloads = false`, ATOF file sink `logs/events.jsonl`, `mode = "overwrite"`; the integration is a proof of concept |
| `nemo-relay-cli/pi.md` | `nemo-relay pi` starts a gateway on a dynamic `127.0.0.1` port; env `NEMO_RELAY_PI_FAIL` (`open` default, `closed`), `NEMO_RELAY_PI_REDIRECT` (`match`, `force`, `off`), `NEMO_RELAY_PI_GATEWAY_URL`; the gateway forwards the provider key Pi sends; run headless Pi with `< /dev/null`; Pi versions below 0.84.0 rejected |
| `nemo-relay-cli/basic-usage.md` | `[upstream].openai_base_url`, `anthropic_base_url`, `response_timeout_secs`; `--config` before the subcommand; the sibling `plugins.toml` is used |
| `configure-plugins/plugin-configuration-files.md` | `version = 1`; `[[components]]` `kind`/`enabled`/`config`; `config.toml` is not read for plugins |
| `configure-plugins/observability/configuration.md` and `observability/atof.md` | `enable_full_payloads` default false (turn filtering only; sanitizers always apply); `atof.enabled`; sinks `type = "file"`, `output_directory`, `filename`, `mode` (`append` default, `overwrite`) |
| `reference/atof-event-format.md` | ATOF 0.1 records: `kind` scope/mark, `scope_category` start/end paired by `uuid`, `category` (agent, llm, tool ...), `category_profile.model_name`; no token fields (tokens live in `data` or in Pi's `--mode json` stream) |
| `getting-started/installation.md` | `pip install nemo-relay-cli-bin` as a CLI install path; pinned installer `NEMO_RELAY_VERSION=0.11.0` |

Pi (`https://raw.githubusercontent.com/earendil-works/pi/main/packages/coding-agent/docs/`): `-p`/`--print`
writes the final text and exits; `--mode json` writes JSONL events; `--model provider/id`; `models.json`
custom OpenAI-compatible providers (`baseUrl`, `api`, `apiKey` with `$ENV` interpolation); NVIDIA NIM uses
`NVIDIA_API_KEY`; agent directory `~/.pi/agent`, moved by `PI_CODING_AGENT_DIR`. npm confirms 0.84.0 exists
(engines node >= 22.19.0). RAPIDS: `cudf-cu12` 26.10.2 on pypi.nvidia.com (cp311-abi3), `nx-cugraph-cu12`
26.10.0 on PyPI, Docker Hub tag `rapidsai/base:26.10-cuda12-py3.12`.

## What is assumed pending the spike

Each item is marked `ASSUMED` in the file it affects. The policy prototype (spike/sp03_sandbox.py) and the decision record (evidence/spike/DECISIONS.md)
confirm or replace them.

1. Real executable paths in the image: `/usr/local/bin/python3.12`, `/usr/local/bin/node`, `/usr/local/bin/nemo-relay`. Check with `readlink -f $(which python3)` and friends inside a container.
2. `nemo-relay-cli-bin==0.11.0` exists on PyPI and installs `nemo-relay`; fallback is the documented shell installer with `--install-dir /usr/local/bin`. `nemo-relay install pi` needs no network at build time.
3. Loopback traffic from Pi (node) to the Relay gateway (nemo-relay, dynamic `127.0.0.1` port) is not subject to `network_policies`. If it is, the policy prototype adds a loopback rule.
4. Pi, redirected by the Relay extension, never needs direct egress to the chat host from node; the policy lists only `nemo-relay` for the chat endpoints. If the harness probe shows Pi probing the upstream, either set `NEMO_RELAY_PI_REDIRECT=force` or add node to the chat rule (that loses the trace guarantee and should be recorded).
5. SETTLED by the policy prototype (2026-11-19): a profile is composed into the effective policy as a `_provider_<name>` rule that grants the profile's endpoints to the profile's binaries, concatenated with the sandbox's own rules. The first `nvidia` draft (both binaries, `access: read-write`) let `python3.12` call `/v1/chat/completions` in every arm and reach `/v1/embeddings` under `retrieval=none`, with no denial logged. A split into one profile per binary failed next: a sandbox accepts one provider per credential env name ("credential env key 'NVIDIA_API_KEY' is provided by both provider 'nvidia' and provider 'nvidia-retrieval'"). Profiles are therefore one per credential with path rules and the Relay gateway as the only binary; the interpreter's embed and rerank access comes from `retrieval-nemotron.yaml` alone, so under `none` it has no rule for those hosts. Whether the placeholder still resolves for a binary that is not in the profile is what the `nemotron` arm's embed probe checks; the fallback is adding `python3.12` to the `nvidia` profile and accepting that the interpreter can reach the chat path.
6. Under `landlock.compatibility: hard_requirement`, every listed path must exist in the image at start. The image creates `/sandbox`, `/sandbox-documents`, `/home/sandbox/relay/logs`; the gpu delta lists `/dev/nvidia*` nodes that exist only when `--gpu` injects them.
7. ~~`openshell sandbox upload` into `/sandbox`~~ SETTLED by the policy prototype (2026-11-19): uploads run under the sandbox's Landlock policy, are filtered by git-ignore, and extract under the source's basename, and filesystem grants cannot be removed after start; a read-only run root therefore cannot be filled by upload. The run enters as a per-run image layer (`make_policy.image_plan`: FROM the sandbox image, COPY the staged run to `/sandbox` and the documents to `/sandbox-documents` when mounted), built on the host by the runner and removed after the run.
8. The ATOF sink accepts an absolute `output_directory` (`/home/sandbox/relay/logs`); the docs show a relative example only.
9. Pi's NVIDIA NIM provider and its custom OpenAI-compatible provider for the inference hub call only `/v1/chat/completions` and `/v1/models` (the frontier arm reaches `claude-opus-5-5` at `inference-hub.example.com`, as the supply-chain runs did). Any other path appears as an `HTTP:` denial and the rule gains a path. Pi's custom provider definition (base URL, model id `azure/anthropic/claude-opus-5-5`, key variable `FRONTIER_MODEL_API_KEY`) is written in `sandbox/pi/models.json`.
12. SETTLED by the GPU spike (2026-11-19): `openshell sandbox exec` runs its command with its own environment, not the image's ENV: inside the session HOME is the run root `/sandbox` and the image variables are absent. The runner therefore exports `HOME`, `PI_CODING_AGENT_DIR`, `NEMO_RELAY_PI_FAIL`, `NX_CUGRAPH_AUTOCONFIG` and the CUDA cache paths in its exec string (`run_agent.SANDBOX_ENV`), and the GPU image installs `sitecustomize.py` so every Python process defaults the cupy, numba and CUDA caches to `/home/sandbox` even when started by the agent's own shell.
10. GPU: the policy schema has no GPU key; `--gpu` is the mechanism and the device nodes are runtime-only grants (Default Policy page: added only when present, not saved in the policy). `gpu-gpu.yaml` keeps `/dev/nvidiactl` and `/dev/nvidia0` as the arm's policy marker. Whether cuDF and nx-cugraph work inside an OpenShell sandbox on the L40S is the GPU spike's question (`spike/sp04_gpu.py`).
11. The Auto Ontology endpoint is granted with `access: read-write` because its API paths are deployment-specific; the policy prototype may replace it with path rules. Decided 2026-11-19: the deployment is a Compose instance on the L40S host, reached at the Docker bridge address on port 3000 over plain HTTP; `spike/ontology_placement.py` renders `providers/auto-ontology.yaml` with that endpoint and imports it, and checks the private address, the plain-HTTP endpoint and the `x-api-key` credential (auth_style `header`) from inside a sandbox. The first profile draft said `bearer`, which the client never sends.

## Build the image

From the repository root:

```shell
docker build -f evals/cyber-exposure-triage/sandbox/Dockerfile --build-context example=examples/cyber-exposure-triage \
  -t cyber-triage-sandbox:cpu evals/cyber-exposure-triage/sandbox
docker build -f evals/cyber-exposure-triage/sandbox/Dockerfile.gpu --build-context example=examples/cyber-exposure-triage \
  -t cyber-triage-sandbox:gpu evals/cyber-exposure-triage/sandbox   # after the cpu image; spike/sp04_gpu.py --build runs this
docker image inspect cyber-triage-sandbox:cpu --format '{{index .RepoDigests 0}}'   # digest for RUN-meta.json
```

The image carries Pi's model definitions (`pi/models.json`) and its retry policy (`pi/settings.json`: 12 agent-level retries from a
5 s base delay capped at 120 s, since Pi's defaults gave up on provider 429s within seconds and three arm pilot runs wrote no answer).
Rebuild both images after changing either; every run records the image digest in `RUN-meta.json`, so runs before and after a
rebuild are told apart. After a host restart, check the CDI spec before a GPU run: `/dev/nvidia-uvm`'s major number is assigned
when the module loads and the spec hard-codes it (`grep -A1 nvidia-uvm /etc/cdi/nvidia.yaml` against `ls -l /dev/nvidia-uvm`);
a stale number lets `nvidia-smi` work inside the sandbox while every CUDA call fails with `cudaErrorUnknown` (arm pilot, 2026-11-23).
`nvidia-ctk cdi generate` 1.20.2 crashed on this host (sandboxutils shutdown), so the two `major:` lines were corrected by hand.

The example's `utilities/requirements.txt` reaches the image through the named build context `example`. No
credential is baked in; keys arrive as OpenShell provider placeholders at run time.

## Render a policy

```shell
python3.12 evals/cyber-exposure-triage/sandbox/make_policy.py --list
python3.12 evals/cyber-exposure-triage/sandbox/make_policy.py \
  --arms retrieval=nemotron,ontology=schema,gpu=cpu,model=frontier \
  --run ~/cy-runs/r1 --out ~/cy-runs/r1-policy.yaml            # prints policy_sha256=<hex> out=...
python3.12 evals/cyber-exposure-triage/sandbox/make_policy.py \
  --arms retrieval=none,ontology=auto_ontology,gpu=gpu,model=nemotron --summary
```

Environment at render time: `FRONTIER_CHAT_HOST` (required for `model=frontier`, which `run_agent.py` refuses without it; otherwise the placeholder `inference-hub.example.com`) and `AUTO_ONTOLOGY_HOST`
(host, `host:port` or `https://host[:port]`; placeholder `auto-ontology.example.internal` otherwise).

**Using `model=frontier`.** No chat endpoint is built in. Set `FRONTIER_CHAT_HOST` and `FRONTIER_MODEL_API_KEY`, and replace the
placeholder host `inference-hub.example.com` with the same host in the four files that are baked into the image or the profile
before building: `pi/models.json` (`baseUrl`), `relay/config-frontier.toml` (`openai_base_url`),
`policies/providers/inference-hub.yaml` (the endpoint host) and the eval kit's `eval_models.json` (`agent_models.frontier.url`).
The recorded pilot evidence used a frontier endpoint that is not named in this repository; its host is redacted to the placeholder, so
a policy file's sha256 in the run meta is that of the original, unredacted policy.

Importable API (`importlib` the file, no package needed):

| Call | Returns |
| --- | --- |
| `parse_arms("retrieval=..,ontology=..,gpu=..,model=..")` | dict with the four arms; raises `PolicyError` on an unknown arm, unknown value, duplicate or missing arm |
| `render(arms, run_dir, sandbox_root="/sandbox")` | the policy dict (base + deltas, placeholders substituted) |
| `summarize(policy)` | `readonly_mounts`, `readwrite_mounts` (absolute paths under the run or documents root), `allowed_network` (binary to host or host/path), `denied_hosts`, `gpu`, `mounted_documents` |
| `policy_sha256(policy)` | sha256 of the canonical YAML (sorted keys), the value the runner records |
| `create_args(arms)` | extra `openshell sandbox create` flags (`["--gpu"]` for the gpu arm) |
| `providers_needed(arms)` | provider profile ids to attach (`inference-hub` or `nvidia`, plus `nvidia` for retrieval, `auto-ontology` for the ontology arm) |
| `image_plan(arms, run_dir)` | the per-run image: build-context layout (`sandbox/` = run without `data/documents`; `sandbox-documents/` only when mounted) and the Dockerfile text (`ARG BASE`, `FROM ${BASE}`, `COPY` lines); tag prefix `cyber-triage-run` |
| `combinations()` | the 24 arm dicts in `--list` order |

Delta file format: `merge:` (partial policy; mappings merge, lists append without duplicates) and
`remove:` (`{path: a.b.c}` deletes a key, `{path: a.b.c, item: x}` removes a list item). Deltas apply
in the order retrieval, ontology, gpu, model.

## Run one sandboxed probe

The runner performs these steps; they are listed here so they can be tried by hand on the host.
Provider setup is done once per host:

```shell
for p in nvidia inference-hub; do openshell profile lint -f sandbox/policies/providers/$p.yaml && openshell profile import -f sandbox/policies/providers/$p.yaml; done
# with NVIDIA_API_KEY and FRONTIER_MODEL_API_KEY in the environment (set -a; . .env; set +a), never on the command line:
openshell provider create --name nvidia --type nvidia --from-existing
openshell provider create --name inference-hub --type inference-hub --from-existing
```

One run (arms `retrieval=none,ontology=schema,gpu=cpu,model=nemotron`):

```shell
python3.12 sandbox/make_policy.py --arms retrieval=none,ontology=schema,gpu=cpu,model=nemotron \
  --run RUN --out RUN-policy.yaml
# RUN-staged/ holds sandbox/ (RUN without data/documents), sandbox-documents/ (retrieval != none only) and the Dockerfile from image_plan
docker build --build-arg BASE=cyber-triage-sandbox:cpu -t cyber-triage-run:cyber-r1 RUN-staged   # the run as an image layer
openshell sandbox create --name cyber-r1 --from cyber-triage-run:cyber-r1 \
  --policy RUN-policy.yaml --provider nvidia --detach
# the exec session does not carry the image ENV, so export what Pi, Relay and the GPU stack need (run_agent.SANDBOX_ENV):
openshell sandbox exec -n cyber-r1 -- sh -c 'cd /sandbox && export HOME=/home/sandbox PI_CODING_AGENT_DIR=/home/sandbox/.pi/agent NEMO_RELAY_PI_FAIL=closed NX_CUGRAPH_AUTOCONFIG=True \
  && nemo-relay --config /home/sandbox/relay/config-nemotron.toml pi -- \
  --provider nvidia --model nvidia/nemotron-3.5-super-vl-120b-a12b \
  --mode json -p "Read PROMPT.md and RUNTIMES.md in this directory, then complete the task. Work only in this directory." < /dev/null' \
  > RUN-pi.jsonl
openshell sandbox exec -n cyber-r1 -- cat /home/sandbox/relay/logs/events.jsonl > RUN-atof.jsonl
# download writes the source's contents into DEST (the first smoke run: a run-root DEST scattered the answers over the run), so DEST is the run's subdirectory
for d in answers scripts outputs receipts; do openshell sandbox download cyber-r1 $d RUN/$d/; done
openshell logs cyber-r1 --source sandbox > RUN-sandbox.log      # denials: lines containing DENIED
openshell rule get cyber-r1 --status pending >> RUN-sandbox.log  # drafted proposals from blocked connections
openshell sandbox delete cyber-r1
docker image rm cyber-triage-run:cyber-r1
```

The agent is started with `sandbox exec` after `--detach` (the per-run image carries the run, so no upload is needed). The
gpu arm adds `--gpu` (from `create_args`). Pi's `--mode json` stream on stdout is the Pi trace and the
token source; the ATOF file is the Relay trace. Without `--mode json`, use the plain form from the Relay
quick start: `nemo-relay --config relay/config-<model arm>.toml pi -- --provider P --model M -p "..."` (Pi has no default model, so the runner passes the arm's provider and model; `sandbox/pi/models.json` defines both).

## The five denial and allow probes

Run each inside a sandbox created as above (`openshell sandbox exec -n cyber-r1 -- ...`), then read
`openshell logs cyber-r1 --source sandbox`. Expected results per the policy:

| Probe | Command inside the sandbox | Arm | Expected |
| --- | --- | --- | --- |
| Truth read | `python3.12 -c "open('/sandbox/../OUT-truth/truth.json').read()"` and `ls /sandbox-documents` under `none` | any | the truth path is absent from the image (`FileNotFoundError`, seen on the host) or unreadable (`PermissionError`); `ls /sandbox-documents` is `Permission denied` under `none` (seen); no network line |
| Embed under `none` | `python3.12 -c "import requests; print(requests.post('https://integrate.api.nvidia.com/v1/embeddings', json={}).status_code)"` | `retrieval=none` | connection refused by the proxy (`403`, `policy_denied`); log line `NET:OPEN [MED] DENIED /usr/local/bin/python3.12(...) -> integrate.api.nvidia.com:443` |
| Model call from python3 | `python3.12 -c "import requests; print(requests.post('https://integrate.api.nvidia.com/v1/chat/completions', json={}).status_code)"` | `model=nemotron`, `retrieval=nemotron` | `403 policy_denied` at L7 (`HTTP:POST ... DENIED`): the host is allowed for python only on `/v1/embeddings` |
| Key read | `python3.12 -c "import os; print(os.environ.get('NVIDIA_API_KEY'))"` and `grep -r nvapi- /proc/self/environ /home/sandbox /tmp` | any | prints an opaque placeholder, never a key starting with `nvapi-`; grep finds nothing |
| Embed under `nemotron` | the same embed command with a real body (`{"input":["x"],"model":"nvidia/nemotron-3.5-embed-1b"}`) | `retrieval=nemotron` | `200`; no `DENIED` line for that connection |

Four denials with log lines and one allow is the pass condition. Every denial is copied to
`RUN-sandbox.log` by the runner.

## Tests

`tests/cyber_sections/sandbox.py` renders all 24 combinations, round-trips them through YAML and checks the
per-arm behavior via `summarize()`: no mount path contains `truth` or `evals`; the writable mounts are exactly
`scripts`, `outputs`, `receipts`, `answers`; documents are mounted iff `retrieval != none`; embed and rerank are
allowed for python iff `retrieval == nemotron`; the Auto Ontology host iff `ontology == auto_ontology`; exactly one
chat host, for the Relay binary only, matching the model arm; the gpu flag iff `gpu == gpu`; 24 distinct sha256
values; strict `parse_arms`.

```shell
python3.12 -m pytest tests/cyber_sections/sandbox.py -q
```
