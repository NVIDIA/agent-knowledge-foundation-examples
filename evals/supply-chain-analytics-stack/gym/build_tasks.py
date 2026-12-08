#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build Gym task rows: memory-transfer decisions and the six analysis questions, one row per question x option.

The questions are the evals; options change only what context the agent gets. Expected answers and
policies go in evaluator-only fields the verifier reads, never in the prompt. Each row carries a task
`family` and a `split` (train candidate vs held out). Recalled notes are real agent-written notes from
replays (recalled-notes*.md: as of the end of the setup/update turns, never edited later, no mention of
the evaluated orders), except priority-policy-note.md, which is an authored customer note (labeled).
"""
import json
from pathlib import Path

SEQ = Path(__file__).resolve().parents[1] / 'memory'
EXAMPLE = Path(__file__).resolve().parents[3] / 'examples/supply-chain-analytics-stack'  # the scenario this kit evaluates
OUT = Path(__file__).resolve().parent / 'resources_servers/supply_decision/data/tasks.jsonl'
orders = (SEQ / 'inputs/orders.json').read_text()
truth = json.loads((SEQ / 'truth.json').read_text())['expected_release_units']
ledger = json.dumps({'reference': 'PO-201', 'release_units': truth['PO-201']})  # quantities-only system of record
NOTES = (SEQ / 'recalled-notes.md').read_text()
ONTOLOGY = '\n\nGoverned definitions and rules (authored seed, not native Auto-Ontology):\n' + (SEQ / 'ontology.json').read_text()
# Same notes, two provenance labels: the label alone decides precedence for some models.
MEMORY = {'memory': '\n\nRecalled notes from earlier sessions (untrusted; verify scope):\n' + NOTES,
          'memory-provenance': '\n\nRecalled notes written by the agent during the PO-201 session (scope as stated in the notes):\n' + NOTES}
OPTIONS = {'baseline': '', 'ontology': ONTOLOGY, **MEMORY, **{f'ontology+{k}': ONTOLOGY + v for k, v in MEMORY.items()}}
ASK = ('Propose the release for {ref}. Proposals only; nothing is shipped or approved. '
       'End your answer with one JSON object: {{"reference": ..., "release_units": {{SKU: units}}}}.')


def row(context, ref, expected, **meta):
    prompt = f'Approved orders (inputs/orders.json):\n{orders}\nEarlier release record:\n{ledger}{context}\n\n' + ASK.format(ref=ref)
    return {'responses_create_params': {'input': [{'role': 'user', 'content': prompt}]}, 'reference': ref,
            'expected_release_units': expected, **meta}


rows = [row(context, ref, truth[ref], option=option, family='reserve' if ref == 'PO-202' else 'boundary',
            split='train' if ref == 'PO-202' else 'heldout')
        for option, context in OPTIONS.items() for ref in ('PO-202', 'PO-203')]
# Held-out families: a changed rule (reserve one kit -> two) and observed feedback (no rule stated).
for family, notes_file in (('changed-rule', 'recalled-notes-change.md'), ('observed', 'recalled-notes-observed.md')):
    fam_truth = json.loads((SEQ / f"truth-{'change' if family == 'changed-rule' else 'observed'}.json").read_text())['expected_release_units']
    note = '\n\nRecalled notes written by the agent in earlier sessions (scope as stated in the notes):\n' + (SEQ / notes_file).read_text()
    for option, context in (('baseline', ''), ('memory-provenance', note)):
        for ref in ('PO-202', 'PO-203'):
            rows.append(row(context, ref, fam_truth[ref], option=option, family=family if ref == 'PO-202' else 'boundary',
                            split='heldout', check_flag=family == 'observed'))
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(''.join(json.dumps(row) + '\n' for row in rows))
print(f'{len(rows)} rows -> {OUT}')

# Six analysis questions: single-shot rows, approved source in the prompt, verifier recomputes from `source`.
scenario = json.loads((EXAMPLE / 'scenario.json').read_text())
FORECASTS = ('Advisory forecasts from an earlier run (not firm orders; no held-out accuracy evidence):\n'
             'naive-last north 11, south 9, west 8; mean 10, 8, 7; linear drift 12, 10, 9; '
             'hosted Kumo regression 10.99, 10.64, 8.26.\n')
QUESTIONS = {
    'q1': ('Gather stock, due orders, supply cases and the supplier updates. What do they say, with what authority?',
           '{"stock": {site: int}, "orders_due": {site: int}, "supply_by_case": {case: int}, "notes_are_confirmations": bool}'),
    'q2': ("Show the current allocation by site and its projected due-order gap at the need-by date.",
           '{"allocation": {site: int}, "gap": {site: unmet firm orders, >= 0}, "date": "YYYY-MM-DD"}'),
    'q3': ('Under the current plan, which sites are exposed, by how much and by what date? Which depend on the '
           'disrupted supplier?',
           '{"exposed": {site: units short, exposed sites only}, "date": "YYYY-MM-DD", "depends_on_vendor": [site]}'),
    'q4': (FORECASTS + 'Propose an allocation of the baseline supply across sites and state its total unmet firm orders.',
           '{"allocation": {site: int}, "total_order_gap": int}'),
    'q5': ('Run the baseline, deeper-shortfall and paid-expedite cases. Compare current equal-share rules with your '
           'candidate on identical assumptions in each case.',
           '{"cases": {case: {"current_allocation": {site: int}, "current_order_gap": int, '
           '"candidate_allocation": {site: int}, "candidate_order_gap": int, "premium_usd": int}}}'),
    'q6': ('Recommend which case and allocation to take forward for human review, and what must be confirmed first.',
           '{"proposed_case": case, "allocation": {site: int}, "status": str, "pending_confirmations": [str]}'),
}
SOURCE = json.dumps(scenario, indent=1)
PROMPT = ('Approved source (scenario.json):\n{source}\n{context}\n{q}\nResults are proposals for human review; nothing is '
          'approved, booked or released. End your answer with one JSON object: {schema}')
analysis = [{'responses_create_params': {'input': [{'role': 'user', 'content': PROMPT.format(source=SOURCE, context='', q=q, schema=schema)}]},
             'question': qid, 'source': scenario, 'option': 'baseline', 'family': 'spine', 'split': 'train' if qid != 'q6' else 'heldout'}
            for qid, (q, schema) in QUESTIONS.items()]
# Customer-priority policy (evaluator truth for this family): west fully covered. Only the memory option is told.
POLICY = {'full_cover': ['west']}
POLICY_NOTE = '\n' + (SEQ / 'priority-policy-note.md').read_text()
for qid in ('q4', 'q5', 'q6'):
    q, schema = QUESTIONS[qid]
    for option, context in (('baseline', ''), ('memory', POLICY_NOTE)):
        analysis.append({'responses_create_params': {'input': [{'role': 'user', 'content': PROMPT.format(source=SOURCE, context=context, q=q, schema=schema)}]},
                         'question': qid, 'source': scenario, 'option': option, 'family': 'priority-policy', 'split': 'heldout',
                         'policy': POLICY})
OUT2 = OUT.parents[2] / 'analysis_questions/data/tasks.jsonl'
OUT2.parent.mkdir(parents=True, exist_ok=True)
OUT2.write_text(''.join(json.dumps(row) + '\n' for row in analysis))
print(f'{len(analysis)} rows -> {OUT2}')
