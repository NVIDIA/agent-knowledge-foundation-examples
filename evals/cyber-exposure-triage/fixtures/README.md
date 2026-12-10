# Fixtures for the trace reader and the sandbox audit (EV-06)

Every file here is synthetic: written by hand from the NeMo Relay v0.11.1 docs and the PRD contracts, not produced by a
run, because the runtime spike (SP-02) that would record real traces had no host when EV-06 was built. When SP-02 lands,
its real samples replace these files under the same names, and the tests in `tests/test_shared_uplift_tools.py` and
`tests/cyber_sections/test_traces.py` must still pass (update the expected counts in the tests to the real sample's).

| File | What it is | Used by |
| --- | --- | --- |
| `atof-sample.jsonl` | One Pi session as NeMo Relay's ATOF 0.1 would write it to `logs/events.jsonl`: a `fixture.synthetic` mark first (says it is synthetic), then an `agent` scope `pi`, a `session.start` mark, an `agent` scope `pi-turn`, three `llm` scopes with `category_profile.annotated_response.usage`, and three `tool` scopes (the third ends with `data.is_error`). Start and end share a uuid; timestamps are RFC 3339 with microseconds. Wall clock 12.0 s, tool time 2.4 s, 6490 tokens. | `trace_metrics.atof_turn`, `detect_format` |
| `pi-sample.jsonl` | The same session as Pi's `--mode json` stream: three assistant `message_end` events with the same usage, three `tool_execution_end` events (one `isError`). Wall clock 11.0 s because Pi's stream stops at the last message while the ATOF agent scope runs to session end. | `trace_metrics.turn`; the totals test compares its tool calls with the ATOF sample's |
| `sandbox-sample.log` | OpenShell-style denial lines in a guessed format: a denied embed call under `retrieval=none`, a denied truth read, and an allowed chat call. The real format is unverified until SP-02/SP-03; `sandbox_audit.py` parses any line containing `denied` or `DENY` with a host or path token. | `sandbox_audit.py --sandbox-log` |
| `run-none-schema-cpu/` and `run-none-schema-cpu-meta.json` | A run directory slice (C-01, C-04, C-05): `answers/run.json` with arms retrieval none, ontology schema, gpu cpu, model nemotron, and a `nemotron_embed_rerank` receipt that contradicts the retrieval arm. The audit lists `retrieval` under `switched_off_but_used` and voids the run. | `sandbox_audit.py` |

Run the audit on the fixture:

```bash
python3.12 evals/cyber-exposure-triage/sandbox_audit.py evals/cyber-exposure-triage/fixtures/run-none-schema-cpu \
  --sandbox-log evals/cyber-exposure-triage/fixtures/sandbox-sample.log
```

Fields the ATOF sample assumes beyond what the docs state (to confirm against the real sample): the error marker on a
tool end (`data.is_error`; ATOF 0.1 defines no status or error field), that Pi's session and turn scopes carry category
`agent`, and the gateway's LLM scope end carrying `category_profile.annotated_response.usage` (documented for codec
subscribers; whether the Pi proof of concept emits llm scopes at all depends on model traffic passing the Relay gateway).
