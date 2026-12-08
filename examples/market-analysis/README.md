# Prompt-first market analysis

**Six analysis questions over a synthetic equity market that together exercise four Agent Knowledge Foundation
components, then are checked automatically.** You bring an agent harness; this folder brings the prompts, the data and a few
light utilities, and the agent writes its own analyses. Like the [supply-chain analytics stack example](../supply-chain-analytics-stack/),
it is a runbook with small inputs, not an application. The same folder is the demo and the eval: switches set when a run
directory is prepared turn retrieval, the ontology and the GPU on or off, so two runs measure what each adds.

The data is 36 fictional issuers over 166 trading days (2026-01-02 to 2026-08-31): prices, company news and declared peers,
plus three real, public-domain SEC rule texts. Nothing here is investment advice, and the rules apply to real SEC
registrants, never to the fictional issuers.

## The six questions

Each question is independent and has its own answer file. [RUNBOOK.md](RUNBOOK.md) has the exact wording and answer shapes.

| # | Question | Component it exercises |
|---|---|---|
| 1 | What do we have? Tables, reconciliation, and issuers and median 20-session return per sector | **Auto Ontology** text-to-SQL |
| 2 | Who led and lagged, and how did news line up with what followed? | The agent's pandas analysis (**cuDF** on a GPU) |
| 3 | Which sessions were unusual? | The agent's scikit-learn or pandas analysis (**cuML** on a GPU) |
| 4 | Who moves together? | The agent's NetworkX analysis (PageRank, **nx-cugraph** on a GPU) |
| 5 | What does a model expect for the next five sessions? | **Kumo**, the hosted `nvidia/kumo-relational` model |
| 6 | What does Form 8-K Item 1.05 require, and what should we take forward? | **Nemotron embed and rerank** retrieval |

For Questions 1 to 4 the agent writes short pandas, scikit-learn and NetworkX scripts and runs them with
`utilities/accelerate.py` (about 100 lines), which installs RAPIDS' zero-code-change accelerators (cudf.pandas, cuml.accel,
nx-cugraph) first when the machine has a usable GPU, so the same script runs on cuDF, cuML and nx-cugraph, and records which
engine ran it. A component that is unavailable is reported as **blocked** with a reason, never faked.

> **GPU speed depends on data size.** At the example's 36 issuers (about 6,000 price rows) the GPU is *slower* than the
> CPU: in the eval kit's fixed workload on an H100, 2.5 to 10 times slower per analysis, and loading takes 1.1 s instead of
> 0.05 s, because there is too little work to cover moving the data to the GPU. The GPU is faster from about 10,000 issuers
> (1.4 to 9.6 times) and 6 to 13.5 times faster at 50,000, with the same results within tolerance. To see the benefit,
> prepare the run with `--scale 10000` or more and compare it with a `--gpu off` run;
> [the kit's GPU study](../../evals/market-analysis/README.md#gpu-acceleration) has the numbers.

## How it works

```mermaid
flowchart LR
    subgraph AGENT["Agent side (what the agent sees)"]
        IN["RUNBOOK · RUNTIMES · settings.json<br/>scenario · data · utilities"] --> AG["Your agent harness + its own model"]
        SK[".agents/skills/ (library skills)"] --> AG
        AG --> OUT["answers/q1..q6.json<br/>environment.json · receipts"]
    end
    AG -->|"Q1-Q4, accelerate.py"| TOOLS["Agent's pandas · scikit-learn · NetworkX<br/>RAPIDS on a GPU"]
    AG -->|"Q5"| KUMO["Kumo<br/>(hosted, build.nvidia.com)"]
    AG -->|"Q6"| RET["Nemotron embed + rerank or BM25<br/>(build.nvidia.com)"]
    AG -->|"Q1, REST or MCP"| ONTO["Auto Ontology<br/>(deployed service)"]
    subgraph EVAL["Eval kit: evals/market-analysis (withheld from the agent)"]
        CHK["check_run.py<br/>recomputes against an answer key"] --> JUD["Rubric judge<br/>reads the evidence"]
    end
    OUT --> CHK
    OUT --> JUD
```

The evaluator lives in a separate [eval kit](../../evals/market-analysis/README.md), runs afterwards in its own context,
and the agent is never given its answer key or rubric. `check_run.py`
compares every number with an answer key recomputed from the data (Question 3 with the news shocks planted in it), checks
that each answer carries the receipt of the component it used (Auto Ontology's SQL, the engine each script ran on, the Kumo
graph, the retrieved passages), and requires the GPU when the machine has one and the run did not switch it off. The rubric judge, a model called with
the same build.nvidia.com key, reads the narrative and evidence that a script cannot check.

## Use

> **NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

1. **Set up** (Python 3.12): `uv pip install -r utilities/requirements.txt`, adding `utilities/requirements-gpu.txt` (RAPIDS)
   on a GPU host. Set `NVIDIA_API_KEY`, a build.nvidia.com key, outside Git: one key covers Kumo, retrieval and the judge.
   Auto Ontology needs a deployed service (its `nvidia-ontology-setup` skill; Docker Compose works on one machine) that
   ingests the SQLite database from `utilities/build_database.py`, with semantic compilation turned on, and an API token in
   `AUTO_ONTOLOGY_API_TOKEN` or a file named by `AUTO_ONTOLOGY_TOKEN_FILE`.
2. **Prepare a run directory**, from the repository root:
   `python3.12 examples/market-analysis/utilities/prepare_run.py /tmp/run`. It copies what the agent may see (no README, no
   eval kit), installs the skills into `/tmp/run/.agents/skills`, and writes `settings.json`. The defaults are the demo: the 36
   issuers, the three rule texts, Nemotron retrieval, Auto Ontology on, the GPU when usable, Kumo on.
3. **Run the agent** in `/tmp/run` with [RUNBOOK.md](RUNBOOK.md) as its prompt; [RUNTIMES.md](RUNTIMES.md) tells it which
   commands it has. It needs no access to the repository. It writes scripts in `scripts/` and saves `answers/q1.json` to
   `q6.json`.
4. **Evaluate** in a separate context, from the repository root, with the [eval kit](../../evals/market-analysis/README.md).
   It runs the checks, builds the judge's episode from the run's answers and receipts, and calls the judge:

   ```bash
   python3 evals/market-analysis/evaluate_run.py /tmp/run /tmp/run-eval --judge "$JUDGE_MODEL" [--result final-message.md]
   ```

**Eval mode: one switch off.** Prepare a second run directory that differs in one switch, run the same agent there, and pass
it as the baseline; the summary reports the checks, judge verdict and analysis time of both and the difference:

| Switch (`prepare_run.py`) | Values (default first) | Question |
|---|---|---|
| `--retrieval` | `nemotron`, `bm25`, `none` | 6 |
| `--documents` | `rules` (three rule texts), `corpus` (725 CFR sections from `utilities/build_corpus.py`) | 6 |
| `--ontology` | `on`, `definitions` (after the kit's `push_definitions.py`), `off` | 1 |
| `--gpu` | `auto`, `off` | 2 to 4 |
| `--scale` | the example's 36 issuers, or N issuers from `utilities/scale_data.py` (the GPU pays off from about 10,000) | 1 to 5 |
| `--kumo` | `on`, `off` | 5 |

```bash
python3.12 examples/market-analysis/utilities/prepare_run.py /tmp/off --retrieval none
python3 evals/market-analysis/evaluate_run.py /tmp/run /tmp/eval --judge "$JUDGE_MODEL" --baseline /tmp/off
```

The kit's uplift and GPU studies are the deeper, controlled versions of these comparisons. The rule texts rebuild with
`utilities/fetch_documents.py` (needs the network); the data and answer key rebuild from the kit.

## Layout

| Path | Contents | Show the agent? |
|---|---|---|
| `RUNBOOK.md`, `RUNTIMES.md`, `scenario.json`, `models.json`, `data/` | Questions, the commands available, definitions, endpoints and model ids, tables and rule texts | yes |
| `utilities/` | `accelerate.py` (GPU bootstrap and engine receipt), `ontology_ask.py` (Auto Ontology REST), `retrieve.py`, `kumo_predict.py`, `build_database.py`, and the switches' `scale_data.py` and `build_corpus.py` | yes |
| `utilities/prepare_run.py` | Builds a run directory and its `settings.json` | the operator runs it |
| `README.md` | This overview | **no** |
| [`evals/market-analysis/`](../../evals/market-analysis/README.md) | The eval kit: data generator, answer key, checker, judge, uplift studies, verification log | **no** |

## Status

- **Verified:** every component ran live. Auto Ontology (Docker Compose, ingesting the SQLite database) answered Question 1
  through its REST gateway and over MCP with SQL whose sector counts and median returns equal the answer key; Kumo, Nemotron
  embed and rerank, and the judge each ran with one build.nvidia.com key. `accelerate.py` runs the same plain pandas,
  scikit-learn and NetworkX script on an H100 (RAPIDS 26.06) and on the CPU. The checker passes answers built from the key
  and rejects the corrupted, malformed and forged answers, and the off-switch mismatches, its self-test tries.
- **One recorded agent run (2026-11-04):** a model-driven agent (a Claude Code subagent given only a prepared run directory
  with the default settings) answered all six questions, writing its own pandas and NetworkX scripts, which ran on cuDF and
  nx-cugraph on an H100; Auto Ontology, Kumo and Nemotron retrieval all ran live, nothing was blocked. `evaluate_run.py`
  passed it: 67 of 67 checks (Question 3 found 7 of the 12 planted shocks in its top 10) and all six criteria of the
  `nvidia/nemotron-3-ultra-550b-a55b` judge. The run caught that Question 5's Kumo query did not ask about the five sessions
after the anchor; the query is fixed and Question 5 was re-answered and re-scored. One run by one agent, so no difficulty or
pass rate is claimed;
  [the run and its evaluation](../../evals/market-analysis/evidence/agent-run-20261104/).
- **What each component adds** is measured in the [eval kit](../../evals/market-analysis/README.md): definitions written for
  the ontology questions turn 1/7 into 7/7 when given as text (Auto Ontology: 1/7 as compiled, 3/7 with them), retrieval
  fixes the two rules the model misremembers (9/11 to 11/11), and a fixed GPU workload is 5.9 to 13.5 times faster at 50,000
  issuers while slower at the example's 36.
- **Limits:** the checker cannot prove the host or authenticate a hand-written receipt (the judge reads the evidence).

Details, numbers and known soft spots are in the kit's [STATUS.md](../../evals/market-analysis/STATUS.md).
