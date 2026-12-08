#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build Gym task rows for the cyber exposure triage example: one single-shot row per deterministic question per OUT.

  python3.12 evals/cyber-exposure-triage/gym/build_tasks.py OUT [OUT ...] --out resources_servers/cyber_exposure/data/tasks.jsonl

OUT is a directory the example's generator wrote (manifest.json, data/, questions.json). Gold is seed-specific, so each
row's expected answer is recomputed here with reference.solve(OUT) and the row carries the OUT path as `data_dir`: the
agent needs the directory to answer and the verifier can recompute the same gold from it when a row has no
expected_answer. The four rubric tasks are left out; a judge grades those outside the Gym (grade.py).

Row fields: responses_create_params (the prompt), family (the task's category), task_id, seed, preset, data_dir, split
(validation for the gated tasks and urgent-remediation, train for the rest) and the evaluator-only fields
expected_answer and grading (the task's grading block from tasks.json). Rows are not committed: build them locally for
the OUT directories you run against.
"""
import argparse
import json
import sys
from pathlib import Path

GYM = Path(__file__).resolve().parent
KIT = GYM.parent
EXAMPLE = KIT.parents[1] / 'examples/cyber-exposure-triage'
DEFAULT_OUT = GYM / 'resources_servers/cyber_exposure/data/tasks.jsonl'
URGENT_TASK = 'urgent-remediation'
sys.path.insert(0, str(KIT))
from reference import solve  # noqa: E402

RULES = """You are helping an agency's cyber team prioritize open scanner findings over a synthetic estate. Answer the one question
below from the data directory {data_dir} (read only; nothing else is written). manifest.json gives the as-of time
(`as_of`, here {as_of}) and the telemetry window. data/db/estate.sqlite and data/csv/ hold the estate tables (assets,
services, sensors, cloud instances, IP leases, software inventory, scanner findings, segments, interfaces, firewall
rules, trust edges, controls, exceptions, change tickets; data/README.md is the dictionary). data/documents/ holds the
SOPs, security bulletins, golden-image release notes and memos with manifest.json (doc_id, type, title, issued,
supersedes). data/telemetry/<class>/day=YYYY-MM-DD/part-0.parquet is OCSF-shaped telemetry, one file per class and day.
data/public/ holds the KEV snapshot, EPSS scores, CISA Vulnrichment values and NVD records; the public texts (BOD 26-04,
its implementation guidance, the revoked BOD 22-01, NIST SP 800-40r4) are documents of type public. ontology/semantic-model.json
states the definitions an analyst intends. python3.12 with pandas, numpy, networkx and pyarrow is available.

Rules. The as-of time rules everything: it decides which firewall rules are in force, which lease held an IP at an event
time, whether an exception is still valid and which bulletin revision is current (supersedes); nothing dated after it
enters an answer. Definitions come from the SOP documents (high-value asset, open finding, internet-facing, authorized
scanner, how firewall rules are evaluated); the codes in the tables are opaque until you read them, and a guessed
definition is wrong by design. Telemetry endpoints are IPs: attribute an event to an asset through the lease in force
at the event time, or through edr_hosts for device_uid; IPs are reassigned within the window. Leads are not verdicts: a
version-string match, a CVSS score, an EPSS score or exploit-pattern traffic alone makes nothing urgent. Propose, never
act: no containment, patching, ticketing or outbound calls.

Question `{task_id}`: {question}

End your answer with one JSON object on its own line: {{"answer": {shape}}}. Use {shape_hint}."""

SHAPES = {
    'set_match': ('["AS-...", ...]', 'a JSON list of asset ids (or rule ids where the question asks for rules), in any order, no duplicates'),
    'exact': ('<object or id>', 'the exact object the question asks for (keys as named), or the bare id string when it asks for one id'),
    'numeric_tolerance': ('{"name": <integer>, ...}', 'an object whose keys are exactly the names the question lists, with integer values'),
}


def tasks():
    return json.loads((KIT / 'tasks.json').read_text())['tasks']


def deterministic_tasks():
    return [t for t in tasks() if t['grading']['mode'] != 'rubric']


def split_of(task):
    return 'validation' if task.get('gated') or task['id'] == URGENT_TASK else 'train'


def prompt_for(task, data_dir, as_of):
    shape, hint = SHAPES[task['grading']['mode']]
    return RULES.format(data_dir=data_dir, as_of=as_of, task_id=task['id'], question=task['question'], shape=shape, shape_hint=hint)


def rows_for(out_dir):
    """The deterministic rows for one generated OUT directory, gold recomputed with reference.solve."""
    out_dir = Path(out_dir).resolve()
    manifest = json.loads((out_dir / 'manifest.json').read_text())
    gold = solve(out_dir)
    rows = []
    for t in deterministic_tasks():
        expected = gold['answers'].get(t['id'], t.get('expected_answer'))
        if expected is None:
            raise ValueError(f"no gold answer for {t['id']} in {out_dir}")
        rows.append({
            'responses_create_params': {'input': [{'role': 'user', 'content': prompt_for(t, str(out_dir), manifest['as_of'])}]},
            'family': t['category'], 'task_id': t['id'], 'seed': manifest.get('seed'), 'preset': manifest.get('preset'),
            'data_dir': str(out_dir), 'split': split_of(t),
            'expected_answer': expected, 'grading': t['grading'],
        })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out_dirs', nargs='+', type=Path, metavar='OUT', help="a generator output directory (manifest.json, data/)")
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT, help=f'the tasks.jsonl to write (default {DEFAULT_OUT.relative_to(KIT.parents[1])})')
    a = ap.parse_args(argv)
    rows = []
    for out_dir in a.out_dirs:
        if not (out_dir / 'manifest.json').is_file():
            ap.error(f'{out_dir} has no manifest.json; it is not a generator output directory')
        rows += rows_for(out_dir)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    by_split = {s: sum(r['split'] == s for r in rows) for s in ('train', 'validation')}
    print(f"{len(rows)} rows ({by_split['validation']} validation, {by_split['train']} train) from {len(a.out_dirs)} OUT -> {a.out}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
