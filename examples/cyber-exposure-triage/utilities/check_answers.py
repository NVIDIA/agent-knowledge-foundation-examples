#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that the answer files have the shape PROMPT.md asks for, before you finish.

  python3 utilities/check_answers.py [RUN_DIR]        # default: the current directory

Reads RUN_DIR/questions.json and RUN_DIR/answers/*.json and lists every problem it finds, one line each; the exit status is
1 when there is any. It checks form only: that each file is a JSON object {"answer", "evidence", "blocked"}, that the answer
has the type its question asks for (a list of asset ids, an object with the keys the question names, a rule id), that each
evidence item has the fields of its kind, that `remediation-proposal` has its status and per-asset checks, and that
`answers/run.json` names the four arms. It does not check that an answer is right or that evidence resolves (the reviewer
does that). Standard library only.
"""
import json
import re
import sys
from pathlib import Path

ASSET = re.compile(r'AS-\d+')
CHECKS = ('affected', 'exploited_in_wild', 'reachable', 'mitigated', 'exploited_here')
ARMS = {'retrieval': ('none', 'bm25', 'nemotron'), 'ontology': ('schema', 'auto_ontology'), 'gpu': ('cpu', 'gpu'), 'model': ('frontier', 'nemotron')}
# evidence kind -> {field: type check}; every listed field is required
KINDS = {
    'doc': {'document': str, 'chunk': int},
    'rows': {'table': str, 'key': dict},
    'absence': {'table': str, 'key': dict},
    'telemetry': {'class': str, 'filter': str, 'count': int},
    'receipt': {'path': str},
    'public': {'source': str, 'cve': str},
}


def load(path):
    try:
        return json.loads(Path(path).read_text()), None
    except OSError as exc:
        return None, f'cannot read: {exc.strerror}'
    except ValueError as exc:
        return None, f'not valid JSON: {exc}'


def answer_type(question):
    """What the question asks for: ('list', None), ('object', [keys it names]), ('text', None) for a rule id, or (None, None)."""
    if 'list of asset ids' in question:
        return 'list', None
    m = re.search(r'object with (.+?)(?: \(|\.|$)', question)
    if m:
        return 'object', [k for k in re.findall(r'[a-z][a-z0-9_]*', m.group(1)) if k != 'and']
    if 'object' in question:
        return 'object', None
    if 'the rule id' in question:
        return 'text', None
    return None, None


def check_evidence(items, where):
    if not isinstance(items, list):
        return [f'{where}: "evidence" must be a list of evidence items, got {type(items).__name__}']
    problems = []
    for n, item in enumerate(items):
        label = f'{where}: evidence[{n}]'
        if not isinstance(item, dict):
            problems.append(f'{label} must be an object, got {type(item).__name__}')
            continue
        fields = KINDS.get(item.get('kind'))
        if fields is None:
            problems.append(f'{label} has kind {item.get("kind")!r}; use one of {", ".join(KINDS)}')
            continue
        for field, kind in fields.items():
            value = item.get(field)
            if not isinstance(value, kind) or isinstance(value, bool) or (kind is not int and not value):
                problems.append(f'{label} ({item["kind"]}) needs "{field}" as ' + ('an integer' if kind is int else f'a non-empty {kind.__name__}'))
    return problems


def check_answer(task, question, data):
    where = f'answers/{task}.json'
    if not isinstance(data, dict):
        return [f'{where}: must be an object {{"answer": ..., "evidence": [...], "blocked": null}}, got {type(data).__name__}']
    problems = []
    missing = [k for k in ('answer', 'evidence', 'blocked') if k not in data]
    if missing:
        problems.append(f'{where}: missing key {", ".join(missing)}')
    blocked = data.get('blocked')
    if 'blocked' in data and blocked is not None and not (isinstance(blocked, str) and blocked.strip()):
        problems.append(f'{where}: "blocked" must be null or a reason string')
    if 'evidence' in data:
        problems += check_evidence(data['evidence'], where)
    answer = data.get('answer')
    if blocked is not None and answer is None:
        return problems  # a blocked answer carries no answer
    kind, keys = answer_type(question)
    if kind == 'list' and not (isinstance(answer, list) and all(isinstance(a, str) and ASSET.fullmatch(a) for a in answer)):
        problems.append(f'{where}: "answer" must be a list of asset ids like "AS-12345", got {type(answer).__name__}')
    elif kind == 'object':
        if not isinstance(answer, dict):
            problems.append(f'{where}: "answer" must be an object, got {type(answer).__name__}')
        elif keys and [k for k in keys if k not in answer]:
            problems.append(f'{where}: "answer" lacks key {", ".join(k for k in keys if k not in answer)}')
    elif kind == 'text' and not (isinstance(answer, str) and answer.strip()):
        problems.append(f'{where}: "answer" must be the id as a string')
    elif kind is None and answer in (None, '', [], {}):
        problems.append(f'{where}: "answer" is empty; write the answer, or set "blocked" to the reason')
    if task == 'remediation-proposal':
        problems += check_proposal(where, data)
    return problems


def check_proposal(where, data):
    problems = []
    if data.get('status') != 'PROPOSED_FOR_REVIEW':
        problems.append(f'{where}: "status" must be "PROPOSED_FOR_REVIEW"')
    answer = data.get('answer')
    assets = answer.get('assets') if isinstance(answer, dict) else None
    if not isinstance(assets, list):
        return problems + [f'{where}: "answer" must be an object with an "assets" list']
    for n, asset in enumerate(assets):
        label = f'{where}: assets[{n}]'
        if not isinstance(asset, dict) or not ASSET.fullmatch(str(asset.get('asset_id', ''))):
            problems.append(f'{label} needs an "asset_id" like "AS-12345"')
            continue
        checks = asset.get('checks')
        if not isinstance(checks, dict):
            problems.append(f'{label} ({asset["asset_id"]}) needs a "checks" object with {", ".join(CHECKS)}')
            continue
        for name in CHECKS:
            check = checks.get(name)
            if not isinstance(check, dict) or 'verdict' not in check:
                problems.append(f'{label} ({asset["asset_id"]}): check "{name}" needs {{"verdict": ..., "evidence": [...]}}')
            else:
                problems += check_evidence(check.get('evidence'), f'{label} ({asset["asset_id"]}) check "{name}"')
    return problems


def check_run_json(data):
    where = 'answers/run.json'
    if not isinstance(data, dict):
        return [f'{where}: must be an object {{"arms": {{...}}, "backends": {{...}}}}']
    problems = []
    arms = data.get('arms')
    if not isinstance(arms, dict):
        problems.append(f'{where}: "arms" must be an object with {", ".join(ARMS)}')
    else:
        for arm, values in ARMS.items():
            if arms.get(arm) not in values:
                problems.append(f'{where}: arms.{arm} must be one of {" | ".join(values)}, got {arms.get(arm)!r}')
    if not isinstance(data.get('backends'), dict):
        problems.append(f'{where}: "backends" must be an object naming what actually ran')
    return problems


def check(run):
    run = Path(run)
    questions, error = load(run / 'questions.json')
    if error:
        return [f'questions.json: {error}']
    problems = []
    for q in questions.get('questions', []):
        path = run / 'answers' / f'{q["id"]}.json'
        if not path.is_file():
            problems.append(f'answers/{q["id"]}.json: missing')
            continue
        data, error = load(path)
        problems += [f'answers/{q["id"]}.json: {error}'] if error else check_answer(q['id'], q['question'], data)
    path = run / 'answers' / 'run.json'
    if not path.is_file():
        problems.append('answers/run.json: missing')
    else:
        data, error = load(path)
        problems += [f'answers/run.json: {error}'] if error else check_run_json(data)
    return problems


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = Path(argv[0]) if argv else Path.cwd()
    if not (run / 'answers').is_dir():
        print(f'{run} has no answers/ directory', file=sys.stderr)
        return 2
    problems = check(run)
    for p in problems:
        print(p)
    print(f'{len(problems)} problem(s)' if problems else 'answer files look well formed')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
