# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluator-side replay through the existing Pi harness; not an actor framework.

Usage: replay.py ARM REP [MODEL] [HISTORY] [TURNS]
  ARM: memory (notes file available), control (notes removed), inject (harness recalls notes into context),
       ontology (governed definitions in context, no notes), ontology-inject (both)
  HISTORY: full (earlier proposal incl. rationale) or records (quantities-only ledger)
  TURNS: turns.json (default), turns-supersession.json (reserve withdrawn), turns-change.json (reserve changed)
         or turns-observed.json (no rule stated; quantities-only outcome feedback)
  Output: $MEMTRANSFER_DIR (default /tmp/memtransfer)
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

SEQ = Path(__file__).resolve().parent
MODEL = sys.argv[3] if len(sys.argv) > 3 else json.loads((SEQ.parents[2] / 'examples/supply-chain-analytics-stack/models.json').read_text())['chat']['model']
arm, rep = sys.argv[1], sys.argv[2]
history = sys.argv[4] if len(sys.argv) > 4 else 'full'
turns_file = sys.argv[5] if len(sys.argv) > 5 else 'turns.json'
variant = '' if turns_file == 'turns.json' else Path(turns_file).stem.removeprefix('turns-') + '-'
model_tag = '' if MODEL == 'nvidia/nvidia/nemotron-3-ultra' else MODEL.rsplit('/', 1)[-1] + '-'
run = Path(os.environ.get('MEMTRANSFER_DIR', '/tmp/memtransfer')) / f'{variant}{model_tag}{arm}-{history}-{rep}'  # outside the repo; truth.json never copied
work = run / 'work'
(work / 'inputs').mkdir(parents=True)
(work / 'proposals').mkdir()
(work / 'memory').mkdir()
(run / 'events').mkdir()
shutil.copyfile(SEQ / 'inputs/orders.json', work / 'inputs/orders.json')  # truth.json is never copied
turns = json.loads((SEQ / turns_file).read_text())
for turn in turns['turns']:
    reference = turn.get('reference') or turn['id']
    if turn['id'] == 'transfer':
        if 'memory' not in arm and 'inject' not in arm:
            (work / 'memory/notes.md').unlink(missing_ok=True)  # same discoverable history, no memory notes
        if history == 'records':
            # Both arms: system-of-record ledger keeps quantities only, not the actor's free-text rationale.
            path = work / 'proposals/PO-201.json'
            if path.exists():
                record = json.loads(path.read_text())
                path.write_text(json.dumps({'reference': record.get('reference'), 'release_units': record.get('release_units')}, indent=2))
    system = turns['system_note']
    if 'ontology' in arm and turn['id'] != 'setup':
        # Shared business definitions/rules, delivered like a governed context layer (authored seed, labeled).
        system += '\n\nGoverned definitions and rules (authored seed, not native Auto-Ontology):\n' + (SEQ / 'ontology.json').read_text()
    if 'inject' in arm and (work / 'memory/notes.md').exists() and turn['id'] != 'setup':
        # Harness-side memory read: the interface delivers recalled notes, rather than relying on the actor to look.
        system += '\n\nRecalled notes from earlier sessions (untrusted; verify scope):\n' + (work / 'memory/notes.md').read_text()
    cmd = ['pi', '--mode', 'json', '--no-session', '--no-extensions', '--no-mcp', '--no-skills',
           '--no-prompt-templates', '--no-themes', '--no-context-files', '--no-approve',
           '--tools', 'read,write,ls,find', '--provider', 'nv-inference-hub', '--model', MODEL,
           '--append-system-prompt', system, turn['prompt']]
    with (run / 'events' / f'{reference}.jsonl').open('w') as log:
        code = subprocess.run(cmd, cwd=work, stdout=log, stderr=subprocess.DEVNULL, timeout=420).returncode
    (run / f'{reference}.exit').write_text(str(code))
    if turn['id'] == 'setup':
        ledger = {p.name: p.read_text() for p in (work / 'proposals').glob('*')}  # system of record after setup
    elif not turn.get('reference') and turn['id'] != 'setup':
        # Unscored update/feedback turn: only memory/ may carry it forward. Restore the ledger so drafts or
        # rewritten records cannot leak the update to the no-memory control (equal history across arms).
        for p in (work / 'proposals').glob('*'):
            p.unlink()
        for name, text in ledger.items():
            (work / 'proposals' / name).write_text(text)
print(run)
