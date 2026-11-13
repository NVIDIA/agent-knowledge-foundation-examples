# NeMo Gym environments

Two resources servers, loaded with Gym's `--search-dir`, run through Gym's own
`simple_agent`; nothing here is an agent loop.

| Server | Rows | Verifier |
| --- | --- | --- |
| `supply_decision` | Memory-transfer release decisions × context options (baseline, ontology, memory, provenance labels); held-out changed-rule, observed-feedback and boundary families | Release equality; provider stops labeled apart from reward; `flagged` recorded for observed feedback |
| `analysis_questions` | The example's six questions (single-shot), plus a customer-priority policy family (Q4–Q6, with or without the recalled note) | Recomputes each answer from the scenario: gaps, optimality, proposal-only status, policy |

Every row carries `family`, `option` and `split` (train vs held out). Expected answers and
policies are evaluator-only fields. Rebuild rows after changing the scenario or memory inputs:
`python3.12 gym/build_tasks.py`.

Run with an installed Gym (tested: 0.7.0). Copy this directory first, so the per-server venvs stay out of the repo:

```bash
cp -R evals/supply-chain-analytics-stack/gym ~/gym-env && cd ~/gym-env
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 gym eval run --search-dir . \
  --resources-server supply_decision --agent supply_decision_simple_agent \
  --model-type inference_provider --split validation --num-repeats 5 \
  --model "$MODEL" --model-url "$MODEL_URL" \
  '+policy_api_key=${oc.env:MODEL_API_KEY}' --output ~/gym-run/rollouts.jsonl
```

Use `analysis_questions` in place of `supply_decision` for the six questions.
`$MODEL` / `$MODEL_URL` are the chat model and endpoint in the example's
[`models.json`](../../../examples/supply-chain-analytics-stack/models.json). Rollouts carry
`_ng_task_index`; join them to `tasks.jsonl` for family, option and split. Native follow-ups:
`gym eval profile` (per-row reward), `gym eval reverify` (after a verifier fix).
Results: [`../evidence/gym-v3.json`](../evidence/gym-v3.json).
