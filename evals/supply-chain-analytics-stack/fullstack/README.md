# Run everything

`fullstack.py` sets up and runs the supply-chain example with every optional runtime from one config file, so a person
or an agent can test the whole stack with a few commands. It reuses the example's `prepare_run.py` and `run_agent.py`,
the kit's scorers and `run_study.py`; it adds no second way to do any of those.

## Manual steps

These need a person. `fullstack.py check` tells you which are missing and prints the fix.

1. One key in the example's `.env`: `NVIDIA_API_KEY` from build.nvidia.com, for embed, rerank, parse, Kumo and the
   judge. Nothing copies or prints it. (`NVIDIA_INFERENCE_ENDPOINT` with `NVIDIA_INFERENCE_API_KEY` is optional and only
   points the judge at another OpenAI-compatible endpoint; agent turns never get them.)
2. The harness login (`pi`, `claude` or `codex`), once.
3. GPU: Brev credits, `brev login`, `brev create <name> --gpu <type>` (it spends money), `brev refresh`; the SSH name goes
   into `gpu.host`. `brev stop <name>` when done.
4. Auto Ontology: deploy it with the `nvidia-ontology-setup` skill (Docker Compose locally, or Helm), sign in once to
   create an API token, and put `AUTO_ONTOLOGY_API_URL` and `AUTO_ONTOLOGY_API_TOKEN` into the `.env`. Per data seed,
   connect the run's `data/warehouse.sqlite` as database `warehouse`; the run commands wait for that and load the
   definitions.

## Commands

```bash
K=evals/supply-chain-analytics-stack/fullstack
python3.12 $K/fullstack.py init                 # ../sc-work/fullstack.toml from the template; edit gpu.host, harness.name, runs.*
python3.12 $K/fullstack.py check                # keys and model IDs, harness, skills, Kumo, GPU, Auto Ontology, Docker
python3.12 $K/fullstack.py setup local          # kumo-relational-client for python3.12
python3.12 $K/fullstack.py setup gpu            # gpu_setup.py on gpu.host: RAPIDS and cuOpt, the cuML-on-GPU check, GPU_PYTHON into .env
python3.12 $K/fullstack.py setup ontology       # checks the deployment; prints the manual steps while it is not configured
python3.12 $K/fullstack.py run simple           # one run with every runtime the .env makes available, then evaluate_run.py
python3.12 $K/fullstack.py run enterprise       # per seed: data, one two-turn run per arm (all, no-X per runtime on), score_run.py
python3.12 $K/fullstack.py run benchmark        # gpu/benchmark.py cpu and gpu on gpu.host, --compare, cuOpt on the saved LP
python3.12 $K/fullstack.py run studies          # run_study.py for the retrieval and ontology specs, with Pi's own provider and model
python3.12 $K/fullstack.py report               # WORKSPACE/REPORT.md from every receipt and score file
```

The options go before the command (`fullstack.py --dry-run run benchmark`): `--dry-run` prints the commands a step would run; `--force` redoes steps the state file marks done; `--json` gives
machine-readable results. Every step is idempotent and resumable (`WORKSPACE/fullstack-state.json`). An agent turn
that reaches `runs.turn_timeout_s` is stopped (the runner ends the harness and closes the trace). With Auto Ontology on,
the run commands wait up to `auto_ontology.ingest_wait_s` for each seed's warehouse to be ingested, then load the
definitions; `auto_ontology.timeout_s` is passed to the uplift scripts as `AUTO_ONTOLOGY_TIMEOUT_S`.

"Off means absent" is kept the way the example README describes it: for every runtime a run leaves out, its
`RUNTIMES.md` line is deleted by `prepare_run.py` and its variables are removed from the agent's environment with
`env -u` (the shared `NVIDIA_API_KEY` only when parse, retrieval and Kumo are all off). `run enterprise` pairs are demos
with one runtime removed: the harness keeps its own model key and the network. For a controlled comparison use
`run studies`. It runs Pi only, because Pi's tool shell is what keeps the model's key from the tools and blocks the
network for the off arm; any Pi provider works (`run_study.py --provider --model --model-key`, defaulting to Pi's own
settings).

## Files

| File | Purpose |
| --- | --- |
| `fullstack.py` | The commands above; standard library only |
| `fullstack.toml.example` | Config template; `init` copies it outside the repository |
| `gpu_setup.py` | Runs on the GPU machine: driver to CUDA 12 or 13, `uv` venv, pinned RAPIDS and cuOpt, checks, JSON receipt |
| `../gpu/solve_lp.py` | Solves the benchmark's saved allocation LP with cuOpt (or HiGHS) and compares the optimum |
