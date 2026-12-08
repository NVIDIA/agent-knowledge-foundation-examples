#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create a run directory for the agent: what it may see, with the switches that turn runtimes off.

  python3.12 utilities/prepare_run.py ~/sc-runs/demo                            # the simple scenario
  python3.12 utilities/prepare_run.py ~/sc-runs/ent-a --enterprise ~/sc-runs/ent     # turn 1 on generate_data.py output
  python3.12 utilities/prepare_run.py ~/sc-runs/ent-a --checkpoints ~/sc-runs/ent    # turn 2: freeze answers/q*, add the checkpoints
  python3.12 utilities/prepare_run.py ~/sc-runs/ent-b --enterprise ~/sc-runs/ent --retrieval off --ontology off

Copies the prompt, RUNTIMES.md and models.json, the data (scenario.json, or OUT/data cloned copy-on-write plus timed.py),
and installs the skills into RUN/.agents/skills with the repository's installer, so the agent needs no access to the
repository. Never copies OUT/truth, nor OUT/checkpoints.json before turn 2. Each switch (--gpu, --parse, --retrieval,
--ontology, --kumo; on by default) deletes its RUNTIMES.md line when off and names the variables to unset, since a deleted
line alone leaves the runtime callable. Prints the prompt for the next turn, and the command that runs it headless with
the repository's evals/shared/run_agent.py.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1]
REPO = EXAMPLE.parents[1]
# switch -> (RUNTIMES.md bullet, its sub-bullets under NVIDIA models, variables only it needs)
SWITCHES = {'gpu': ('GPU', (), ('GPU_PYTHON', 'GPU_HOST')),
            'parse': ('NVIDIA models', ('Parse',), ()),
            'retrieval': ('NVIDIA models', ('Embed', 'Rerank'), ()),
            'kumo': ('Kumo', (), ()),
            'ontology': ('Auto Ontology', (), ('AUTO_ONTOLOGY_API_URL', 'AUTO_ONTOLOGY_API_TOKEN'))}
SHARED_KEY = ('NVIDIA_API_KEY', ('parse', 'retrieval', 'kumo'))  # the build.nvidia.com key, and the switches that use it
PROMPTS = {'simple': 'Read PROMPT.md and RUNTIMES.md in this directory, then complete the task. Work only in this directory.',
           'enterprise': 'Read PROMPT-enterprise.md and RUNTIMES.md in this directory, then complete the task. Work only in this directory.',
           'checkpoints': 'Read PROMPT-checkpoints.md and complete the task.'}


def bullet_name(bullet):
    """'Python' from '**Python (always):** ...', 'NVIDIA models' from '**NVIDIA models** (...)'."""
    return bullet[2:].split(':**')[0].split('**')[0].split(' (')[0]


def trim_runtimes(text, off):
    """RUNTIMES.md without the bullets, or NVIDIA models sub-bullets, of the switches in OFF."""
    off = set(off)
    unknown = off - set(SWITCHES)
    if unknown:
        raise ValueError(f'unknown switches: {sorted(unknown)}; known: {", ".join(SWITCHES)}')
    drop_bullets = {SWITCHES[s][0] for s in off if not SWITCHES[s][1]}
    drop_subs = {sub for s in off for sub in SWITCHES[s][1]}
    head, *bullets = text.split('\n- ')
    out = [head]
    for b in bullets:
        name = bullet_name(b)
        if any(name.startswith(d) for d in drop_bullets):
            continue
        if name.startswith('NVIDIA models') and drop_subs:
            first, *subs = b.split('\n  - ')
            subs = [s for s in subs if s.split(' ')[0].rstrip(':,') not in drop_subs]
            if not subs:
                continue
            b = '\n  - '.join([first] + subs)
        out.append(b)
    return '\n- '.join(out).rstrip() + '\n'


def detect_off(text):
    """The switches whose RUNTIMES.md lines are gone, for a run prepared earlier."""
    off = []
    for switch, (bullet, subs, _) in SWITCHES.items():
        present = any(f'\n  - {sub}' in text for sub in subs) if subs else f'**{bullet}' in text
        if not present:
            off.append(switch)
    return off


def variables_to_unset(off):
    """The variables that make the switched-off runtimes callable; the shared key only when every runtime using it is off."""
    out = [v for s in SWITCHES if s in off for v in SWITCHES[s][2]]
    key, users = SHARED_KEY
    if set(users) <= set(off):
        out.append(key)
    return out


def clone_tree(src, dst):
    """An independent copy that costs no disk where the file system clones (APFS cp -c, Linux --reflink)."""
    for cmd in (['cp', '-cR', str(src), str(dst)], ['cp', '-R', '--reflink=auto', str(src), str(dst)], ['cp', '-R', str(src), str(dst)]):
        if subprocess.run(cmd, capture_output=True).returncode == 0:
            return
        shutil.rmtree(dst, ignore_errors=True)
    raise RuntimeError(f'could not copy {src}')


def install_skills(run):
    """The library skills into RUN/.agents/skills, where the harnesses find them."""
    subprocess.run([sys.executable, str(REPO / 'scripts/install_skills.py'), str(run / '.agents' / 'skills')],
                   check=True, capture_output=True, text=True)


def prepare(run, enterprise=None, off=(), skills=True):
    """RUN for turn 1: the simple scenario, or ENTERPRISE (generate_data.py output) with its data cloned. Returns what was placed."""
    if enterprise and not (enterprise / 'data').is_dir():
        raise FileNotFoundError(f'{enterprise} has no data/: not a generate_data.py output')
    run.mkdir(parents=True, exist_ok=True)
    placed = []
    if enterprise:
        if not (run / 'data').exists():
            clone_tree(enterprise / 'data', run / 'data')
        placed.append('data/')
        names = ('PROMPT-enterprise.md', 'models.json', 'timed.py')
    else:
        names = ('scenario.json', 'PROMPT.md', 'models.json')
    for name in names:
        shutil.copy(EXAMPLE / name, run / name)
    placed += list(names)
    (run / 'RUNTIMES.md').write_text(trim_runtimes((EXAMPLE / 'RUNTIMES.md').read_text(), off))
    placed.append('RUNTIMES.md')
    for sub in ('answers', 'scripts', 'outputs'):
        (run / sub).mkdir(exist_ok=True)
    if skills:
        install_skills(run)
        placed.append('.agents/skills/')
    return placed


def checkpoints(run, enterprise):
    """RUN for turn 2: the analysis answers frozen, the checkpoint questions and their prompt added."""
    if not (enterprise / 'checkpoints.json').exists():
        raise FileNotFoundError(f'{enterprise}/checkpoints.json is missing: not a generate_data.py output')
    for q in (run / 'answers').glob('q*'):
        q.chmod(0o444)  # turn 2 may not change the analysis
    shutil.copy(enterprise / 'checkpoints.json', run / 'checkpoints.json')
    shutil.copy(EXAMPLE / 'PROMPT-checkpoints.md', run / 'PROMPT-checkpoints.md')
    return ['checkpoints.json', 'PROMPT-checkpoints.md']


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('run', type=Path, help='the run directory (new, or existing with --checkpoints)')
    turn = p.add_mutually_exclusive_group()
    turn.add_argument('--enterprise', type=Path, metavar='OUT', help='generate_data.py output: its data/ for turn 1')
    turn.add_argument('--checkpoints', type=Path, metavar='OUT', help='the same output, for turn 2 in the run of turn 1')
    for switch, (bullet, subs, _) in SWITCHES.items():
        what = ', '.join(subs) if subs else bullet
        p.add_argument(f'--{switch}', choices=['on', 'off'], default='on', help=f'{what} line(s) in RUNTIMES.md (default on)')
    p.add_argument('--no-skills', action='store_true', help='skip installing the skills (outside this repository)')
    a = p.parse_args()
    if REPO in a.run.resolve().parents:  # the agent could read the eval kit and generated truth from here
        print(f'warning: {a.run} is inside the repository; the agent can reach evals/ from it. Use a directory outside '
              f'it, e.g. ~/sc-runs/demo (run_study.py sandboxes its runs instead).', file=sys.stderr)
    off = [s for s in SWITCHES if getattr(a, s) == 'off']
    try:
        if a.checkpoints:
            if off or a.no_skills:
                p.error('--checkpoints takes no switches: turn 2 keeps the RUNTIMES.md of turn 1')
            if not (a.run / 'answers/q6.json').exists():
                p.exit(1, f'{a.run}/answers/q6.json is missing: turn 2 comes after the analysis\n')
            placed, mode = checkpoints(a.run, a.checkpoints), 'checkpoints'
            off = detect_off((a.run / 'RUNTIMES.md').read_text())
        else:
            if a.run.exists():
                p.error(f'{a.run} exists; a new run needs a new directory (turn 2 is --checkpoints OUT)')
            placed, mode = prepare(a.run, a.enterprise, off, skills=not a.no_skills), 'enterprise' if a.enterprise else 'simple'
    except (FileNotFoundError, RuntimeError) as exc:
        p.exit(1, f'{exc}\n')
    except subprocess.CalledProcessError as exc:
        p.exit(1, f'install_skills.py failed: {(exc.stderr or exc.stdout or "").strip()[-300:]}\n')
    print(f'{a.run} ({mode}): {", ".join(placed)}')
    unset = variables_to_unset(off)
    if off:
        print(f'off: {", ".join(off)}' + (f'; unset {" ".join(unset)} in the agent\'s environment' if unset else ''))
    key, users = SHARED_KEY
    if set(off) & set(users) and not set(users) <= set(off):
        print(f'note: {key} stays for {", ".join(u for u in users if u not in off)}, so what is off is still callable; '
              'score_run.py flags its use')
    env = 'env ' + ' '.join(f'-u {v}' for v in unset) + ' ' if unset else ''
    where = f'in {a.run}' + (', the same session as turn 1' if mode == 'checkpoints' else '') + (f', started with {env.strip()}' if env else '')
    print(f'next: give your agent ({where}) this prompt: "{PROMPTS[mode]}"')
    runner = os.path.relpath(REPO / 'evals/shared/run_agent.py')  # optional: headless, with a trace for the evals
    print(f'  or headless: {env}python3.12 {runner} {a.run} "{PROMPTS[mode]}"' + (' --continue' if mode == 'checkpoints' else ''))


if __name__ == '__main__':
    main()
