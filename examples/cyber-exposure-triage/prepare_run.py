#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a run directory for the cyber exposure triage agent, then open it in any coding harness.

  python3.12 examples/cyber-exposure-triage/prepare_run.py OUT --run RUN [--arms retrieval=nemotron,ontology=schema,gpu=cpu]

OUT is what generate_data.py wrote. RUN gets a copy of OUT (data, ontology, questions.json, manifest.json; hard links
where the filesystem allows), PROMPT.md, models.json and utilities/ from this example, RUNTIMES.md with the bullets of
switched-off runtimes removed, the arm's skills in .agents/skills/ (where harnesses find them; copied from the
repository's .agents/skills/, whose sources skills.lock.json records), and the empty scripts/, outputs/, receipts/,
answers/ the agent writes. retrieval=none also leaves data/documents out, and ontology=schema the Auto Ontology skill.
The evaluator-only sibling OUT-truth is never read or copied, and RUN may not contain it. Put RUN outside this
repository: an agent working in place could otherwise read the eval kit.

Then start the agent in RUN with the one instruction printed at the end. The harness brings its own model. The eval kit
(evals/cyber-exposure-triage/) uses this module to build the same directory for sandboxed, scored runs. Standard library.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parent
REPO = EXAMPLE.parents[1]
REPO_SKILLS = REPO / '.agents' / 'skills'
SKILLS_LOCK = REPO / 'skills.lock.json'

ARMS = {'retrieval': ('nemotron', 'bm25', 'none'), 'ontology': ('schema', 'auto_ontology'), 'gpu': ('cpu', 'gpu')}
DEFAULT_ARMS = 'retrieval=nemotron,ontology=schema,gpu=cpu'
INSTRUCTION = 'Read PROMPT.md and RUNTIMES.md in this directory, then complete the task. Work only in this directory.'
SKILLS_BASE = ('accelerated-computing-cudf', 'cugraph-graph-analysis')
SKILL_ONTOLOGY = 'nvidia-ontology-query'
SKILLS_DIR = Path('.agents') / 'skills'
WRITABLE = ('scripts', 'outputs', 'receipts', 'answers')
OUT_ITEMS = ('data', 'ontology', 'questions.json', 'manifest.json')
EXAMPLE_ITEMS = ('PROMPT.md', 'models.json', 'utilities')
DOCUMENTS = Path('data') / 'documents'
BULLET = re.compile(r'^- \*\*(?P<label>[^*]+?):\*\*')
# Which RUNTIMES.md bullet an arm value switches off: (label prefix, arm, values).
RUNTIME_DROPS = (('GPU', 'gpu', ('cpu',)), ('Nemotron retrieval', 'retrieval', ('none', 'bm25')),
                 ('Auto Ontology', 'ontology', ('schema',)))


class RunnerError(Exception):
    """A condition that stops before anything is built or started."""


def parse_arms(text, known=ARMS, defaults=None):
    """'retrieval=none,ontology=schema,...' -> dict with every arm in known once, each with a known value. An arm not
    given takes its value from defaults (a dict) when one is passed; otherwise every arm must be given."""
    arms = {}
    for part in filter(None, (p.strip() for p in str(text).split(','))):
        if '=' not in part:
            raise RunnerError(f'arm {part!r} is not name=value')
        name, value = (s.strip() for s in part.split('=', 1))
        if name not in known:
            raise RunnerError(f'unknown arm {name!r}; known: {", ".join(known)}')
        if value not in known[name]:
            raise RunnerError(f'unknown value {value!r} for arm {name!r}; known: {", ".join(known[name])}')
        if name in arms:
            raise RunnerError(f'arm {name!r} given twice')
        arms[name] = value
    for a in known:
        if a not in arms and defaults and a in defaults:
            arms[a] = defaults[a]
    missing = [a for a in known if a not in arms]
    if missing:
        raise RunnerError(f'missing arm(s): {", ".join(missing)}')
    return {a: arms[a] for a in known}


def filter_runtimes(text, arms):
    """RUNTIMES.md without the bullets of switched-off arms, and the labels kept. A bullet is its `- **Label:**` line
    plus the following blank lines and lines indented by exactly two spaces."""
    dropped = [prefix for prefix, arm, values in RUNTIME_DROPS if arms[arm] in values]
    out, kept, skipping, in_list = [], [], False, False
    for line in text.splitlines():
        match = BULLET.match(line)
        if match:
            label, in_list = match.group('label').strip(), True
            skipping = any(label.startswith(prefix) for prefix in dropped)
            if not skipping:
                kept.append(label)
        elif in_list and (not line.strip() or (line.startswith('  ') and not line.startswith('   '))):
            pass  # continuation of the current bullet
        elif in_list:
            in_list = skipping = False  # a non-indented line ends the list and is kept
        if not skipping:
            out.append(line)
    return '\n'.join(out).rstrip('\n') + '\n', kept


def has_truth(path):
    return any('truth' in part.lower() for part in Path(path).parts)


def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def copy_tree(src, dst, excluded, skip=None):
    """Copy a file or directory, hard-linking files where possible. Anything named *truth*, __pycache__, *.pyc, and any
    path for which skip(relative path) is true is left out and listed in excluded."""
    src, dst = Path(src), Path(dst)
    if src.is_file():
        if has_truth(src.name):
            excluded.append(str(src))
        else:
            link_or_copy(src, dst)
        return
    for root, dirs, files in os.walk(src):
        root = Path(root)
        rel = root.relative_to(src)
        keep = []
        for d in sorted(dirs):
            if 'truth' in d.lower() or d == '__pycache__' or (skip and skip(rel / d)):
                excluded.append(str(root / d))
            else:
                keep.append(d)
        dirs[:] = keep
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for f in sorted(files):
            if 'truth' in f.lower() or f.endswith('.pyc') or (skip and skip(rel / f)):
                excluded.append(str(root / f))
            else:
                link_or_copy(root / f, dst / rel / f)


def check_paths(out, run):
    """OUT must be generator output; RUN must be fresh and must not contain OUT or its truth sibling."""
    out_r, run_r = Path(out).resolve(), Path(run).absolute()
    if not (out_r / 'manifest.json').is_file() or not (out_r / 'data').is_dir():
        raise RunnerError(f'{out} is not generator output (manifest.json and data/ expected)')
    truth = out_r.with_name(out_r.name + '-truth')
    if run_r == out_r or out_r in run_r.parents:
        raise RunnerError(f'RUN {run} lies inside OUT {out}')
    if run_r in out_r.parents or run_r in truth.parents or run_r == truth:
        raise RunnerError(f'RUN {run} would contain OUT or its evaluator-only sibling {truth.name}; choose a fresh path')
    if has_truth(run_r.name):
        raise RunnerError(f'RUN name {run_r.name!r} contains "truth"')
    if run_r.exists() and any(run_r.iterdir()):
        raise RunnerError(f'RUN {run} exists and is not empty; choose a fresh path')
    return out_r, run_r


def skills_for(arms):
    return list(SKILLS_BASE) + ([SKILL_ONTOLOGY] if arms['ontology'] == 'auto_ontology' else [])


def install_skills(run, arms, excluded):
    """Copy the arm's skills from the repository's .agents/skills/ into RUN/.agents/skills. Every skill must be one
    skills.lock.json records (scripts/install_skills.py keeps the two in step)."""
    names = skills_for(arms)
    locked = {entry['name'] for entry in json.loads(SKILLS_LOCK.read_text())['skills']}
    missing = [n for n in names if n not in locked or not (REPO_SKILLS / n / 'SKILL.md').is_file()]
    if missing:
        raise RunnerError(f'skills not in .agents/skills/ and skills.lock.json: {", ".join(missing)}')
    for name in names:
        copy_tree(REPO_SKILLS / name, Path(run) / SKILLS_DIR / name, excluded)
    return names


def build_run(out, run, arms):
    """Build RUN. Returns the skills, the RUNTIMES.md labels kept and the source paths left out."""
    out_r, run_r = check_paths(out, run)
    run_r.mkdir(parents=True, exist_ok=True)
    excluded = []
    # copy_tree's skip sees paths relative to the item being copied, so under data/ the documents are 'documents'.
    skip_documents = (lambda rel: Path(rel) == Path(DOCUMENTS.name)) if arms['retrieval'] == 'none' else None
    for item in OUT_ITEMS:
        if not (out_r / item).exists():
            raise RunnerError(f'{out_r / item} is missing from OUT')
        copy_tree(out_r / item, run_r / item, excluded, skip=skip_documents if item == 'data' else None)
    for item in EXAMPLE_ITEMS:
        copy_tree(EXAMPLE / item, run_r / item, excluded)
    runtimes, kept = filter_runtimes((EXAMPLE / 'RUNTIMES.md').read_text(), arms)
    (run_r / 'RUNTIMES.md').write_text(runtimes)
    for name in WRITABLE:
        (run_r / name).mkdir(exist_ok=True)
    skills = install_skills(run_r, arms, excluded)
    for path in run_r.rglob('*'):
        if has_truth(path.relative_to(run_r)):
            raise RunnerError(f'{path} carries a truth name inside RUN; aborting')
    return {'skills': skills, 'runtimes_kept': kept, 'excluded': excluded}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path, help='generator output (OUT)')
    ap.add_argument('--run', required=True, type=Path, help='run directory to create (RUN)')
    ap.add_argument('--arms', default=DEFAULT_ARMS,
                    help=f'which runtimes RUN lists; an arm left out keeps its default ({DEFAULT_ARMS})')
    args = ap.parse_args(argv)
    if REPO in args.run.resolve().parents:  # the agent would work in place and could read the eval kit
        print(f'warning: {args.run} is inside the repository; the agent can reach evals/ from it. Use a directory outside '
              f'it, e.g. ~/cy-runs/r1.', file=sys.stderr)
    try:
        built = build_run(args.out, args.run, parse_arms(args.arms, defaults=parse_arms(DEFAULT_ARMS)))
    except RunnerError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    print(f'RUN {args.run}: runtimes {built["runtimes_kept"]}, skills {built["skills"]}')
    print(f'\nStart your coding agent in {args.run} and send this instruction:\n\n  {INSTRUCTION}\n')
    print('For example: claude "<instruction>", codex "<instruction>" or pi "<instruction>", run from that directory.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
