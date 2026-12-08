#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create a run directory for one run of the six questions, with the switches that turn demo mode into eval mode.

  python3.12 examples/market-analysis/utilities/prepare_run.py RUN_DIR [--scale N] [--documents rules|corpus]
      [--retrieval nemotron|bm25|none] [--ontology on|definitions|off] [--gpu auto|off] [--kumo on|off] [--corpus-from DIR]

Copies what the agent may see (RUNBOOK.md, RUNTIMES.md, scenario.json, models.json, data/, utilities/), installs the
skills into RUN_DIR/.agents/skills, where the agent's harness finds them (so the agent needs no access to the repository,
which holds the eval kit's answers), and writes RUN_DIR/settings.json, which the agent, the utilities and the eval kit read.
Defaults are the demo: the example's 36 issuers, three rule texts, Nemotron retrieval, Auto Ontology on, GPU when usable.
Two runs that differ in one switch measure what that component adds: `evaluate_run.py RUN_ON OUT --baseline RUN_OFF`.

  --scale N        N issuers from utilities/scale_data.py instead of the example's 36 (the GPU pays off from about 10,000)
  --documents      rules (data/documents) or corpus (725 CFR sections; built with the network unless --corpus-from)
  --retrieval      Question 6's method; none answers without retrieval
  --ontology       Question 1 through Auto Ontology as compiled (on), after the eval kit's push_definitions.py (definitions,
                   the operator's step), or without it (off)
  --gpu            auto uses a usable GPU; off forces the CPU (the GPU switch's baseline)
  --kumo           off answers Question 5 as not run
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1]
REPO = EXAMPLE.parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('run', type=Path)
    ap.add_argument('--scale', type=int, default=0, help='issuers; 0 keeps the example data')
    ap.add_argument('--documents', choices=['rules', 'corpus'], default='rules')
    ap.add_argument('--retrieval', choices=['nemotron', 'bm25', 'none'], default='nemotron')
    ap.add_argument('--ontology', choices=['on', 'definitions', 'off'], default='on')
    ap.add_argument('--gpu', choices=['auto', 'off'], default='auto')
    ap.add_argument('--kumo', choices=['on', 'off'], default='on')
    ap.add_argument('--corpus-from', type=Path, help='an existing build_corpus.py output to copy instead of fetching')
    ap.add_argument('--no-skills', action='store_true', help='do not install the skills (e.g. already installed globally)')
    a = ap.parse_args()
    if a.scale and a.ontology != 'off':
        ap.error('--scale needs --ontology off, unless Auto Ontology has ingested the scaled database (then pass --ontology on knowingly)')
    run = a.run
    if REPO in run.resolve().parents:  # the agent could read the eval kit's answers from here
        print(f'warning: {run} is inside the repository; the agent can reach evals/ from it. Use a directory outside it, '
              f'e.g. /tmp/run.', file=sys.stderr)
    run.mkdir(parents=True, exist_ok=False)
    for name in ('RUNBOOK.md', 'RUNTIMES.md', 'scenario.json', 'models.json'):
        shutil.copy2(EXAMPLE / name, run / name)
    shutil.copytree(EXAMPLE / 'data', run / 'data')
    shutil.copytree(EXAMPLE / 'utilities', run / 'utilities', ignore=shutil.ignore_patterns('__pycache__', 'prepare_run.py'))
    for sub in ('answers', 'scripts', 'outputs', 'receipts'):
        (run / sub).mkdir()
    if a.scale:
        subprocess.run([sys.executable, str(EXAMPLE / 'utilities' / 'scale_data.py'), str(run / 'data'), '--issuers', str(a.scale),
                        '--source', str(EXAMPLE / 'data')], check=True)
    if a.documents == 'corpus':
        if a.corpus_from:
            shutil.copytree(a.corpus_from, run / 'data' / 'corpus')
        else:
            subprocess.run([sys.executable, str(EXAMPLE / 'utilities' / 'build_corpus.py'), str(run / 'data' / 'corpus')], check=True)
    skills = None
    if not a.no_skills:
        subprocess.run([sys.executable, str(REPO / 'scripts' / 'install_skills.py'), str(run / '.agents' / 'skills')],
                       check=True, capture_output=True)
        skills = '.agents/skills/'
    settings = {'scale': a.scale or 36, 'documents': a.documents, 'retrieval': a.retrieval, 'ontology': a.ontology,
                'gpu': a.gpu, 'kumo': a.kumo, 'skills': skills}
    (run / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    print(json.dumps({'run': str(run), **settings}))


if __name__ == '__main__':
    main()
