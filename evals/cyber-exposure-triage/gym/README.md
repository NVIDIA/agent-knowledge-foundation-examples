# NeMo Gym environment

One resources server, `cyber_exposure`, loaded with Gym's `--search-dir` and run through Gym's own
`simple_agent`; nothing here is an agent loop. It covers the 15 deterministic questions of
[`../tasks.json`](../tasks.json) (grading modes `set_match`, `exact`, `numeric_tolerance`). The four rubric
tasks are not in the Gym; [`../grade.py`](../grade.py) writes them to judge episodes.

| Server | Rows | Verifier |
| --- | --- | --- |
| `cyber_exposure` | One single-shot row per deterministic question per generated OUT directory: the agent prompt (the example's [`PROMPT.md`](../../../examples/cyber-exposure-triage/PROMPT.md) rules condensed, the one question, the answer shape and the data directory to read) | Parses the final answer as JSON (`{"answer": ...}` or a bare list or object), grades it with the kit's `grade.check` against the gold `reference.py` computed for that seed, reward 1.0 or 0.0; a provider stop or unparseable output is labelled in `decision_status` apart from the reward; `urgent-remediation` also returns `metrics.urgent_metrics` (precision, recall, FP rate, missed) in `extras` |

Every row carries `family` (the task's category), `task_id`, `seed`, `preset`, `data_dir` (the OUT path) and
`split`: `validation` for the gated tasks and `urgent-remediation`, `train` for the rest (`bod-timelines`,
`intrusion-timeline`). `expected_answer` and `grading` are evaluator-only fields the verifier reads; when a row
has no `expected_answer` the verifier recomputes it from `data_dir` with `reference.solve`.

## Build the rows locally

Gold is seed-specific and the rows name a local OUT path, so `resources_servers/cyber_exposure/data/` holds
only `.gitkeep` and the rows are never committed. Generate an estate, then build:

```bash
python3.12 examples/cyber-exposure-triage/generate_data.py --preset small --seed 7 --out runs/cy-7
python3.12 evals/cyber-exposure-triage/gym/build_tasks.py runs/cy-7 \
  --out evals/cyber-exposure-triage/gym/resources_servers/cyber_exposure/data/tasks.jsonl
```

Pass several OUT directories for several seeds; each contributes 15 rows. Rebuild after regenerating data or
changing `tasks.json`.

## Run

Tested elsewhere with an installed Gym (0.7.0). The Gym was not installed or run in this checkout, so the
integration check I-EV-1 (one validation pass with any model, rewards matching gold) is blocked until someone
runs the command below under an installed Gym.

Run in place, so the verifier finds the kit's `grade.py` and `reference.py` three directories up:

```bash
cd evals/cyber-exposure-triage/gym
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 gym eval run --search-dir . \
  --resources-server cyber_exposure --agent cyber_exposure_simple_agent \
  --model-type inference_provider --split validation --num-repeats 3 \
  --model "$MODEL" --model-url "$MODEL_URL" \
  '+policy_api_key=${oc.env:MODEL_API_KEY}' --output ~/gym-run/cyber-rollouts.jsonl
```

To keep the per-server venvs out of the repository, copy this directory instead
(`cp -R evals/cyber-exposure-triage/gym ~/gym-env && cd ~/gym-env`) and point the verifier at the kit:
`export CYBER_KIT=/path/to/repo/evals/cyber-exposure-triage`. `$MODEL` / `$MODEL_URL` are a chat model and
endpoint from the example's [`models.json`](../../../examples/cyber-exposure-triage/models.json). The policy
must be able to read `data_dir`; a single-shot prompt with no tools answers from the text alone, so an agent
with file and Python tools over the OUT directory is what the rows are written for. Rollouts carry
`_ng_task_index`; join them to `tasks.jsonl` for `task_id`, `family`, `seed` and `split`. Native follow-ups:
`gym eval profile` (per-row reward), `gym eval reverify` (after a verifier fix; the server is stateless).

## Tests

`tests/cyber_sections/gym.py` builds rows for small seed 7, checks the fields, splits and that every expected
answer equals the generator's truth, and calls the verifier function directly (gold wrapped as `{"answer": ...}`
rewards 1.0, a wrong answer 0.0, unparseable text is `no_decision` with reward 0.0). It runs without the Gym:
`app.py` imports `nemo_gym` behind a guard and the test asserts the guard.
