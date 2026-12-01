# Runtime spike: decision record (SP-05)

Phase 0 of the cyber-exposure-triage PRD ran on the Brev L40S host between 2026-11-18 and 2026-11-19. Every claim
below links to an evidence file in this directory or to a commit on `feat/cyber-exposure-triage`. Decisions that
changed the PRD are D-14 and D-15; open decisions OD-03 and OD-05 are resolved here.

## Versions on record

From [versions.json](versions.json) (`spike/record_versions.py`, host `brev-qygxlcs5d`, 2026-11-18) and the SP-04 image
checks ([sp-04-gpu.json](sp-04-gpu.json)):

| Component | Version | Where |
| --- | --- | --- |
| OpenShell | 0.1.9 (gateway running) | host |
| Pi coding agent | 0.84.0 | host and sandbox image |
| NeMo Relay CLI | 0.11.0 (`doctor pi` ok) | host and sandbox image |
| Node | 24.22.3 | host and sandbox image |
| Python | 3.12.16 | host and sandbox image |
| Docker | 29.10.0 (client and server; CDI spec dirs `/etc/cdi`, `/var/run/cdi`) | host |
| NVIDIA driver / GPU | 565.57.01 / L40S 46068 MiB, CDI `nvidia.com/gpu=0` | host, injected into GPU sandboxes |
| Kernel | 6.8.0-149-generic (HWE on Ubuntu 22.04), Landlock in the LSM list | host |
| RAPIDS in the GPU image | cudf-cu12 26.6.0 (cudf 26.06.00), nx-cugraph-cu12 26.6.0, cupy-cuda12x 14.2.0, pandas 2.3.3, networkx 3.7 | `cyber-triage-sandbox:gpu` from `utilities/requirements-gpu.txt` |

## Decisions

### 1. Harness: Pi, inside OpenShell, behind NeMo Relay (OD-03 resolved: no Codex fallback needed)

Pi 0.84.0 completed the three-step probe (read a file, run Python, write `answers/probe.json`) with both model arms
under Relay ([sp-02-frontier.json](sp-02-frontier.json), 9.1 s, 4 tool calls; [sp-02-nemotron.json](sp-02-nemotron.json),
8.7 s, 5 tool calls). Relay's ATOF file parsed with every scope paired by uuid and agent, llm and tool scopes present,
tool scopes equal to Pi's tool calls (S-SP-3). Pi, Relay and Python run inside OpenShell sandboxes created from the
sandbox image (SP-03, SP-04). Codex, the OD-03 fallback, is not needed and is not configured.

Pi has no default model: the runner passes `--provider <nvidia|inference-hub> --model <id>` per model arm (`576d67e`),
and both arms' providers are defined in `sandbox/pi/models.json` with keys as `$ENV` references. Relay's redirect mode
`match` works for the built-in-style `nvidia` provider and the custom `inference-hub` provider alike, because Relay's Pi
extension names the model's endpoint on each request; `force` is never needed.

### 2. Model arms (D-14)

The API catalog retired `nvidia/nemotron-3-super-120b-a12b` on 2026-10-03 (410 Gone, kept as
[sp-02-nemotron-retired-model.json](sp-02-nemotron-retired-model.json)). The Nemotron arm is
`nvidia/nemotron-3.5-super-vl-120b-a12b` (same 120B / 12B-active class; tool calling verified). The frontier arm is
`claude-opus-5-5` through the inference hub as `azure/anthropic/claude-opus-5-5` (D-12).

### 3. Token source

The ATOF llm end event carries the upstream `usage` object in `data.usage` for both arms (OpenAI shape; the inference hub
reports the prompt as `cache_creation_input_tokens`). Pi's `--mode json` `message_end.usage` carries per-message counts but
on the hub its `input` is 2 to 4 tokens per call, so the trace task reads ATOF `data.usage` (or Pi's `totalTokens`),
never Pi's `input` alone. Observation: the ATOF llm start event carries the full request content even with
`enable_full_payloads = false`, so trace files hold prompts.

### 4. Policy shape (C-07) and what OpenShell 0.1.9 actually enforces

Rendered policies and the effective policies OpenShell composed are beside each run:
[sp-03-none-policy.yaml](sp-03-none-policy.yaml) / [-effective](sp-03-none-policy-effective.yaml),
[sp-03-nemotron-policy.yaml](sp-03-nemotron-policy.yaml) / [-effective](sp-03-nemotron-policy-effective.yaml),
[sp-04-gpu-policy.yaml](sp-04-gpu-policy.yaml) / [-effective](sp-04-gpu-policy-effective.yaml).

- Keys used: `version: 1`; `filesystem_policy.include_workdir: false`, `read_only`, `read_write`;
  `landlock.compatibility: hard_requirement`; `process.run_as_user/run_as_group: "1000"`;
  `network_policies.<rule>.{name, endpoints[].{host, port, protocol: rest, enforcement: enforce, rules: [- allow: {method, path}]}, binaries[].path}`.
  REST allow rules need the `allow` wrapper; bare `- method/path` is rejected as an unknown field (`678997a`).
- Per-binary egress holds at both layers. Under `retrieval=none` the interpreter's embed and chat calls were refused at
  connect (`NET:OPEN [MED] DENIED /usr/local/bin/python3.12 -> integrate.api.nvidia.com:443 [reason:transparent_tcp_policy_denied]`,
  [sp-03-none-sandbox.log](sp-03-none-sandbox.log)). Under `retrieval=nemotron` embed and rerank returned 200 from the
  interpreter and the chat call was refused at L7 with a 403 body naming the policy and rule
  (`policy_denied`, `embed_nemotron`, `POST /v1/chat/completions`; [sp-03-nemotron.json](sp-03-nemotron.json)). L7
  denials are not written as `DENIED` lines in `openshell logs --source sandbox`; the 403 body is the record.
- Relay's gateway is the only binary allowed to the chat endpoints; it sits on loopback inside the sandbox and makes the
  upstream call itself, so the model-endpoint rule names `/usr/local/bin/nemo-relay` and Pi's `node` has no egress rule.
- The run root is read-only and the four run directories, `/home/sandbox` and `/tmp` are writable, confirmed by writes
  inside the sandbox ([sp-04-gpu.json](sp-04-gpu.json) `writable_dirs`). The truth path is absent from the sandbox.
- Credentials: `NVIDIA_API_KEY` inside the sandbox is a 57-character placeholder, not an `nvapi-` key, and a grep over
  `/proc/self/environ`, home and `/tmp` finds no key material. The placeholder resolves for the interpreter through the
  arm's own rule plus the profile's host binding even though the interpreter is not a profile binary.

### 5. Provider profiles compose into the policy (one profile per credential)

OpenShell turns each attached profile into a `_provider_<name>` rule that grants the profile's endpoints to the
profile's binaries, concatenated with the sandbox's rules. The first `nvidia` draft (both binaries, `access: read-write`)
let the interpreter reach the chat path in every arm and the embed path under `none`, with no denial logged
(`1481c8d`). A split into one profile per binary was refused at create because a sandbox accepts one provider per
credential env name (`4733a55`). Final shape: `nvidia` carries `NVIDIA_API_KEY` with path rules for chat, embed and
rerank and `nemo-relay` as its only binary; `inference-hub` carries `FRONTIER_MODEL_API_KEY` with the two chat paths;
`providers_needed` attaches them per arm.

### 6. The run enters the sandbox as a per-run image layer (D-15)

`openshell sandbox create --upload` is filtered by git-ignore (`runs/` is ignored), extracts under the source's
basename, and runs under the sandbox's Landlock policy; filesystem grants cannot be removed after start. A read-only run
root cannot be filled by upload, so the runner builds `cyber-triage-run:<run>` FROM the sandbox image with the staged
run copied to `/sandbox` (and documents to `/sandbox-documents` when mounted), creates from it, and removes it after
the run; the image id is the run's content hash (`7e9ffef`). `docker` must be beside `openshell` on the host.

### 7. Exec environment

`openshell sandbox exec` runs its command with its own environment, not the image's `ENV`: `HOME` is the run root and
the image variables are absent. The runner exports `HOME`, `PI_CODING_AGENT_DIR`, `NEMO_RELAY_PI_FAIL`,
`NX_CUGRAPH_AUTOCONFIG` and the CUDA cache paths in its exec string (`run_agent.SANDBOX_ENV`, `e83a608`), and the GPU
image installs `sitecustomize.py` so every Python process defaults the cupy, numba and CUDA caches to `/home/sandbox`
(falling back to `/tmp/sandbox-cache` when a path is not writable).

### 8. GPU inside the sandbox (OD-05 resolved: the GPU agent arm runs sandboxed)

`openshell sandbox create --gpu` from the GPU image: device nodes present, `libcuda` `cuInit` 0 with one device,
`nvidia-smi` sees the L40S, a cuDF groupby ran on the device, `nx.bfs_edges(..., backend='cugraph')` ran, and
`python -m cudf.pandas` reported `LOADED` ([sp-04-gpu.json](sp-04-gpu.json), outcome `supported`). The GPU device grants
are runtime-only (not shown by `openshell policy get`); `gpu-gpu.yaml` keeps `/dev/nvidiactl` and `/dev/nvidia0` as the
arm's marker. Two image facts: `libcuvs.so` needs `libnvrtc.so.12` from the nvrtc wheel, which the RAPIDS loaders miss
silently, so the image preloads nvrtc and the build asserts the cuGraph chain loads (`b7ef1a6`); the root-run build
check left the cupy cache root-owned, fixed with a chown (`e3d6a98`). The fixed benchmark (FA-02) remains a host run.

## Known limits

- `ls -la /dev` is denied inside the sandbox (the device nodes are reachable by path); directory listing of `/dev` is not
  granted by the base policy.
- The sandbox log carries connection-level denials; L7 denials are visible only in the proxy's 403 response body and
  in `openshell policy get --full`'s rule names, so the runner's denial count reads both the log and the responses.
- The ATOF sink records request content on llm start events regardless of `enable_full_payloads`; trace files must be
  treated as holding prompts.
- The `sp-03-none` evidence predates the rerank probe (its last check is named `denials_logged`); the `nemotron` run has
  the full set.
- The catalog's embed model answered 503 for several minutes on 2026-11-19 from both the host and the sandbox; the
  rerank path was added as a second allow probe so a service outage cannot masquerade as a policy result.
- CDI device discovery is read at gateway start; a gateway started before CDI was configured needs a restart (docs).
- The first sandboxed Pi run under the per-arm policy (I-AG-1) has not been executed yet; SP-02 ran Pi outside the
  sandbox and SP-03/SP-04 ran probes inside it.
