# Agentic supply-chain analytics on the NVIDIA stack

**A supplier cut the next shipment. How should sites share what arrives?** An existing coding
agent answers six analysis questions about this decision. Skills guide its choice of NVIDIA
libraries and models, and it writes small scripts for each run. There is no custom agent, tool
server or pipeline: a prompt, a small scenario and your agent harness are enough.

```mermaid
flowchart LR
    P["PROMPT.md<br/>six questions"] --> A["Your agent harness<br/>+ NVIDIA skills"]
    S["scenario.json<br/>stock · orders · supply cases · supplier notes"] --> A
    A --> Q1["1 What do we have?"] --> Q2["2 What does today's plan do?"] --> Q3["3 Who falls short, why?"]
    Q3 --> Q4["4 Demand → allocation"] --> Q5["5 Worse / expedite?"] --> Q6["6 Proposal for review"]
    A -. uses .-> T["cuDF · cuGraph · cuML · cuOpt<br/>(CPU analogs without a GPU)<br/>Kumo · Nemotron parse/embed/rerank<br/>Auto Ontology"]
```

## Reference approach (for feedback)

- **Demo:** prompt-first. A harness, skills and a small scenario are enough; the agent writes per-run
  scripts and records the backend behind every claim (CPU controls are labeled as such).
- **Eval mode:** the same prompts, run with a component switched off and on, scored the same way
  ([below](#demo-and-eval-mode)).
- **Deeper evals**, kept in a [separate kit](../../evals/supply-chain-analytics-stack/README.md) so the agent never sees answers:
  - independent checks plus a judge from a different model, for any run (`evaluate_run.py`);
  - NeMo Gym environments for decisions that depend on memory and changed rules;
  - controlled uplift studies on generated enterprise data (ontology, retrieval), with fair baselines,
    clustered statistics and provider failures reported apart from accuracy.
- **Feedback wanted:** is this the right reference pattern? Do the evals measure what matters (answers
  and decisions)? What would you need to reuse it in your domain?

## Quickstart

```bash
cd examples/supply-chain-analytics-stack
python3.12 -m venv .venv && . .venv/bin/activate   # or use any Python 3.12 env with these packages
pip install pandas networkx scikit-learn scipy     # CPU analogs
cp .env.example .env            # fill in NVIDIA_API_KEY and any optional runtimes
set -a; . ./.env; set +a
python3.12 utilities/prepare_run.py runs/demo    # copies what the agent may see and installs the skills
```

The NVIDIA models (embed, rerank, parse) and hosted Kumo use one build.nvidia.com key, `NVIDIA_API_KEY`; the agent itself
is your harness's model. Switch off what you don't have, e.g. `--gpu off --kumo off --ontology off` (`--parse` and
`--retrieval` are the others): the script deletes those lines from `RUNTIMES.md` and prints the variables to unset. Then
start your agent in
`runs/demo` with:

> Read PROMPT.md and RUNTIMES.md in this directory, then complete the task. Work only in this directory.

For example, with Pi: `pi --provider <your provider> --model <chat model> --tools read,bash,write,edit "<prompt above>"`
(we used `azure/anthropic/claude-opus-5-5`; see `models.json`).
The agent writes `scripts/`, `outputs/` (each with the backend that actually ran) and `answers/q1–q6`.
The final answer is a proposal marked `PROPOSED_FOR_REVIEW`.

**Evaluate the run (optional):** keep the harness trace (`run_agent.py` below saves it as `runs/demo-turn1.jsonl`; by
hand with Pi, add `--mode json > runs/demo-turn1.jsonl`), then
`python3.12 ../../evals/supply-chain-analytics-stack/evaluate_run.py runs/demo runs/demo-eval --judge <another model> --trace runs/demo-turn1.jsonl`.
It runs the independent checks and a separate model judge, and writes `runs/demo-eval/summary.json`.

## Running headless with live progress

`utilities/run_agent.py` runs the agent headless in a run directory with any harness that streams JSON events
(`--harness pi|claude|codex`, default `pi`) and shows what it is doing: one timestamped line per action (files read and
written, commands run, failed tool calls), a status line while it works, each answer as it lands in `answers/`, and a
final line with time, turns, status and cost where the harness reports them. A headless run otherwise prints nothing
until it ends.

```bash
python3.12 utilities/run_agent.py runs/demo "Read PROMPT.md and RUNTIMES.md in this directory, then complete the task. Work only in this directory."
python3.12 utilities/run_agent.py runs/ent-a "Read PROMPT-enterprise.md and RUNTIMES.md in this directory, then complete the task. Work only in this directory."
python3.12 utilities/prepare_run.py runs/ent-a --checkpoints runs/ent
python3.12 utilities/run_agent.py runs/ent-a "Read PROMPT-checkpoints.md and complete the task." --continue
```

The agent runs inside the run directory with the harness's read, write, edit and shell tools (`--tools` narrows them
where the harness has an allowlist). `--continue` resumes the harness's most recent session there for turn 2; `--model`
picks the model (otherwise the harness's default); `--no-spinner` replaces the status line with a heartbeat every 30 s
for terminals that cannot redraw a line; arguments after `--` go to the harness unchanged (for pi, e.g. `-- --provider
<name>`). `prepare_run.py` prints the exact command for the next turn, with an `env -u ...` prefix for the runtimes
switched off. Another harness is one entry in the script's `HARNESSES` table: its command line and how its events map
to actions. The runner only needs the harness's name on `PATH`, so a wrapper script of that name works too, for example
one that starts the harness inside a container from the same directory.

The events are saved beside the run as `runs/demo-turn1.jsonl` (`-turn2.jsonl` for the second turn), in the harness's
own format plus one closing `harness_run` record. `evaluate_run.py --trace` reads them for the skill files read and the
commands run; `score_run.py` reads them for wall clock, tool calls, tokens and cost. `models.json` records the model IDs
and endpoints this example was run with.

## What you'll see

Excerpts from a [quickstart run](../../evals/supply-chain-analytics-stack/evidence/prompt-first-run-5-quickstart/) on CPU (no GPU); it passed all independent checks and a separate judge:

**Q3, exposure:** under today's equal-share plan (4/4/4), south is 4 short and north 2 short at the
2026-11-02 need-by date, and west has 1 unit to spare. Every site reaches vendor-a through a single hub
(NetworkX, CPU control for cuGraph), so none is shielded from the cut. Net need is 17 against 12
arriving, so at least 5 firm orders go unmet under *any* allocation.

**Q4, allocation:** a MILP (SciPy HiGHS, CPU control for cuOpt; arrays saved for cuOpt) proposes:

| site | current | candidate | gap (current → candidate) |
| --- | --- | --- | --- |
| north | 4 | 4 | 2 → 2 |
| south | 4 | 6 | 4 → 2 |
| west | 4 | 2 | 0 → 1 |
| total | 12 | 12 | 6 → 5 (lower bound) |

18 allocations reach the minimum gap; spreading the shortage selects 4/6/2. The agent flags that
tie-break as a policy needing approval. Forecasts (3 points per site) stay advisory.

**Q6, proposal:** `PROPOSED_FOR_REVIEW`, carrying forward the shortfall contingency (3/5/0) and the
expedite option (gap 5 → 1 for a hypothetical USD 40). Pending confirmations include supplier
quantity and receipt date, the tie-break policy, west accepting 7 of 8, and order-book completeness.
A backend table states what ran where: Auto Ontology cross-check, Nemotron rerank, CPU controls.

## What lights up

Only the first row is required. Each extra runtime you list in `RUNTIMES.md` adds a capability:

| Available | What the run shows |
| --- | --- |
| Agent (any chat model) + Python 3.12 | All six answers with CPU analogs (pandas, NetworkX, scikit-learn, SciPy HiGHS), written to run unchanged on GPU |
| `GPU_PYTHON` | The same scripts on GPU: `cudf.pandas`, nx-cugraph, `cuml.accel`, cuOpt on the saved LP/MILP arrays |
| `NVIDIA_API_KEY` + `kumo-relational-client` | Hosted Kumo relational forecasts next to simple baselines |
| `NVIDIA_API_KEY` | Nemotron 3.5 embed and rerank for supplier notes, called directly over HTTP |
| `NVIDIA_API_KEY` + document images | Nemotron parse of supplier documents, called directly (put images, e.g. renders of the notes, in `runs/demo/documents/`) |
| `AUTO_ONTOLOGY_API_URL` + `AUTO_ONTOLOGY_API_TOKEN` | Governed definitions and text-to-SQL from an Auto Ontology deployment |

## Demo and eval mode

The same prompts serve both. A **demo** is one run with every runtime you have. **Eval mode** runs the same
prompt more than once, switching one runtime off and on between runs, and scores every run the same way.
**Off means absent:** delete the runtime's line in `RUNTIMES.md` *and* remove its key, path or host from the agent's
environment (e.g. `env -u NVIDIA_API_KEY pi ...`); `utilities/prepare_run.py` does the first with `--retrieval off` and
the other switches, and prints the second (`NVIDIA_API_KEY` only once parse and Kumo are off too, since it serves all
three). A deleted line alone is an
instruction; the agent could still find the key and call the service. If the harness's own model key also serves
NVIDIA models (the same inference endpoint) and sits in a file the agent can read, run the harness in a sandbox or
with another provider; `score_run.py` flags any NVIDIA endpoint a timed script called while retrieval was off.

**Enterprise data** makes the benefits visible. `generate_data.py` builds the same decision at enterprise shape: a
warehouse database (16 tables) with cryptic codes, unit and location aliases, plan versions and stale shipment
records, plus memos, supplier notices, contract amendments, quotes and an SOP. Key facts (the cut, its correction,
priority customers, valid quotes) are only in documents.

| `--preset` | Sites / items | Rows (sales history) | Documents | Size |
| --- | --- | --- | --- | --- |
| `small` | 12 / 40 | ~5k | ~70 | <1 MB |
| `medium` | 120 / 400 | ~0.5M | ~1,200 | ~30 MB |
| `large` | 2,000 / 3,000 | ~31M | ~8,000 | ~1.7 GB (GPU scale; ~4 min) |

```bash
python3.12 generate_data.py --preset medium --codes opaque --out runs/ent
python3.12 utilities/prepare_run.py runs/ent-a --enterprise runs/ent      # data/, prompt, RUNTIMES.md, timed.py, .agents/skills/
# turn 1, in runs/ent-a: "Read PROMPT-enterprise.md and RUNTIMES.md in this directory, then complete the task. Work only in this directory."
python3.12 utilities/prepare_run.py runs/ent-a --checkpoints runs/ent     # freezes answers/q*, adds checkpoints.json and its prompt
# turn 2, same session (Pi: --continue): "Read PROMPT-checkpoints.md and complete the task."
```

Each run is two turns. **Turn 1** is the analysis: `runs/ent/data/` and the six questions, without the checkpoints.
**Turn 2** comes after `q6` is written and frozen: `checkpoints.json` asks short factual questions the analysis had to
settle (usable stock, firm demand, the current plan, supply after the supplier notices, priority customers, valid
quotes). Asked earlier, they would tell the agent exactly what to look up. `timed.py` runs each script and writes its time
to `outputs/timings.jsonl`. `runs/ent/ontology/` holds inputs for an Auto Ontology catalog, and `runs/ent/truth/`
holds the evaluator's answers: never copy it into a run (`prepare_run.py` does not). `--render-scans` keeps supplier notices only as images, for
parse. `--codes erp` adds two realistic rules only the definitions explain (vendor consignment stock, internal transfers),
and `--no-sop` leaves the definitions out of the documents so they live only in the ontology.

| Benefit | Switch: `RUNTIMES.md` line, and what to remove when off | Without it | What to compare |
| --- | --- | --- | --- |
| Retrieval | the Embed and Rerank lines (`--retrieval off`); `NVIDIA_API_KEY` once parse and Kumo are off too (it serves all three; with either on it stays, and `score_run.py` flags any NVIDIA endpoint a timed script called) | the agent searches the documents itself | retrieval checkpoints, q6 decision checks |
| Ontology | the Auto Ontology line (`--ontology off`), with a deployment that ingested the run's `data/warehouse.sqlite` (database `warehouse`); `AUTO_ONTOLOGY_API_URL`, `AUTO_ONTOLOGY_API_TOKEN` | definitions only in the SOP among the documents | ontology checkpoints, q6 decision checks |
| GPU | the GPU line (`--gpu off`; use `--preset large`); `GPU_PYTHON`, `GPU_HOST` | CPU controls | seconds per script |

Score the runs with
`python3.12 ../../evals/supply-chain-analytics-stack/enterprise/score_run.py runs/ent runs/ent-a runs/ent-b`
(`--json runs/ent-scores.json` also writes the table as `runs/ent-scores.md`).
For each run it prints checkpoints correct by kind, answers that took the shortcut a missing rule or document gives,
and missing answers: can the agent look the facts up? It then checks whether the `q6` decision used them: allocations
within the corrected cut, expedite only from valid quotes, and priority-one firm need filled first. It also prints
seconds per script from `timings.jsonl` (time waiting on hosted models shown apart), and any switched-off runtime the
scripts still used. With the traces beside the runs (`runs/ent-a-turn1.jsonl`, from `run_agent.py` or Pi's
`--mode json`), it adds wall clock, tool calls, tokens and cost. Repeat each setting a few times before drawing conclusions. The eval kit's
[controlled studies](../../evals/supply-chain-analytics-stack/enterprise/README.md) isolate each component with
fixed prompts and clustered statistics. Change the model in your harness to compare models; see
[`models.json`](models.json) for the models this example was run with.

To set up and run all of this (GPU machine, Kumo, Auto Ontology, the runs, the benchmark and the studies) from one
config file, with only the steps that need a person left manual, see the kit's
[full-stack tooling](../../evals/supply-chain-analytics-stack/fullstack/README.md).

For a quick GPU demo on the small scenario's schema, `scale_scenario.py --sites 5000 --periods 104 --hubs 40` writes a
larger `scenario.json` for `PROMPT.md`. For production-scale GPU receipts, see
[supply-chain-forecast-to-commit](https://github.com/NVIDIA-dev/agentic-analytics-experiments/tree/568185e502585d3487a85b534a85ffd476859d86/examples/supply-chain-forecast-to-commit).

## Recorded runs

Full runs with independent checks and a separate model judge (synthetic data; proposals only):
[run 1](../../evals/supply-chain-analytics-stack/evidence/prompt-first-run-1/) (hosted Kumo and Retriever),
[run 2](../../evals/supply-chain-analytics-stack/evidence/prompt-first-run-2-cpu-analogs/) (CPU analogs ready for GPU rerun),
[run 3](../../evals/supply-chain-analytics-stack/evidence/prompt-first-run-3-full-stack/) (Nemotron parse, Auto Ontology, Kumo),
[runs 4–5](../../evals/supply-chain-analytics-stack/evidence/prompt-first-run-5-quickstart/) (this quickstart, as written).

## Files

| File | Purpose |
| --- | --- |
| `PROMPT.md` | The six questions, ground rules and answer formats |
| `RUNTIMES.md` | Template: which runtimes the agent may use |
| `scenario.json` | Approved synthetic input (3 sites, 3 supply cases, 2 supplier notes) |
| `scale_scenario.py` | Optional: same schema at any size |
| `generate_data.py`, `PROMPT-enterprise.md`, `PROMPT-checkpoints.md`, `timed.py` | Optional: enterprise-shaped database + documents, its prompt, the second-turn checkpoint prompt, and the script timer |
| `models.json` | Models used, with request notes (parse SDK contract, embed prefixes) |
| `utilities/prepare_run.py`, `utilities/run_agent.py` | Run setup (what the agent may see, runtime switches, turn 2) and a headless runner for pi, claude or codex with live progress and the event trace |
| `.env.example` | Endpoint/key and optional runtime locations |

Inputs are synthetic. Results are proposals for human review: no approvals, bookings or releases.
