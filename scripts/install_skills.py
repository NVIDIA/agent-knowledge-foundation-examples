#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install the examples' agent skills where an agent harness finds them, or refresh them from the libraries.

  python3 scripts/install_skills.py DEST                 # e.g. runs/demo/.agents/skills (project skills for that run)
  python3 scripts/install_skills.py --global             # ~/.agents/skills, for every project
  python3 scripts/install_skills.py --refresh [--libraries ~/nvidia-libraries]   # re-import from each library's main

The skills live in .agents/skills/, the Agent Skills project location that Pi, Claude Code, Codex and other harnesses
discover. Most come byte-for-byte from the libraries' own repositories: cuDF, cuML, cuOpt and Auto Ontology publish
skills on their main branches. Kumo and cuGraph publish none yet, so kumo-prediction and cugraph-graph-analysis are
maintained here. skills.lock.json records each skill's source repository and commit.

--refresh reads each library's main: from a local clone under --libraries when there is one (its origin/main, so
fetch first), otherwise a shallow sparse clone from GitHub. It rewrites .agents/skills/ and skills.lock.json; review
the diff and rerun the tests. Standard library and git only.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / '.agents' / 'skills'
LOCK = ROOT / 'skills.lock.json'
LIBRARIES = {  # repository -> skills the examples use, from <repository>/skills/<name> on main
    'NVIDIA/cudf': ['accelerated-computing-cudf'],
    'NVIDIA/cuml': ['cuml'],
    'NVIDIA/cuopt': ['cuopt-numerical-optimization-formulation', 'cuopt-numerical-optimization-api', 'cuopt-user-rules',
                     'cuopt-routing-api-python', 'cuopt-server-api-python', 'cuopt-multi-objective-exploration',
                     'cuopt-install'],
    'NVIDIA/auto-ontology': ['nvidia-ontology-query', 'nvidia-ontology-setup', 'nvidia-ontology-management'],
}
OWN = {  # maintained in this repository until the library publishes a skill
    'kumo-prediction': 'Kumo (kumo-relational-client) publishes no agent skill yet.',
    'cugraph-graph-analysis': 'rapidsai/cugraph has no skill on main; first proposed in rapidsai/cugraph#5674 (closed).',
}


def install(dest):
    lock = json.loads(LOCK.read_text())
    dest.mkdir(parents=True, exist_ok=True)
    for entry in lock['skills']:
        target = dest / entry['name']
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(SKILLS / entry['name'], target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    print(json.dumps({'installed': [e['name'] for e in lock['skills']], 'to': str(dest)}))


def git(*args, cwd=None):
    return subprocess.run(['git', *args], cwd=cwd, capture_output=True, check=True).stdout


def fetch_library(repo, names, libraries):
    """{name: {relative path: bytes}} and the commit, from main."""
    local = libraries / repo.split('/')[1] if libraries else None
    with tempfile.TemporaryDirectory() as tmp:
        if local and (local / '.git').exists():
            where, ref = local, 'origin/main'
        else:
            where, ref = Path(tmp) / 'repo', 'HEAD'
            git('clone', '--quiet', '--depth', '1', '--filter=blob:none', '--sparse', f'https://github.com/{repo}.git', str(where))
            git('sparse-checkout', 'set', *[f'skills/{n}' for n in names], cwd=where)
        commit = git('rev-parse', ref, cwd=where).decode().strip()
        files = {}
        with tarfile.open(fileobj=BytesIO(git('archive', '--format=tar', ref, *[f'skills/{n}' for n in names], cwd=where))) as tar:
            for member in tar.getmembers():
                if member.isfile():
                    name, rel = member.name.split('/', 2)[1:]
                    files.setdefault(name, {})[rel] = tar.extractfile(member).read()
    missing = [n for n in names if n not in files]
    if missing:
        sys.exit(f'{repo}@{commit[:8]}: no skills/{missing} on main')
    return commit, files


def refresh(libraries):
    entries = []
    for repo, names in LIBRARIES.items():
        commit, skills = fetch_library(repo, names, libraries)
        for name in names:
            folder = SKILLS / name
            if folder.exists():
                shutil.rmtree(folder)
            for rel, data in skills[name].items():
                (folder / rel).parent.mkdir(parents=True, exist_ok=True)
                (folder / rel).write_bytes(data)
            entries.append({'name': name, 'source': f'https://github.com/{repo}', 'path': f'skills/{name}', 'commit': commit})
            print(f'{name}: {repo}@{commit[:10]} ({len(skills[name])} files)')
    for name, why in OWN.items():
        entries.append({'name': name, 'source': 'this repository', 'note': why})
    stale = sorted(p.name for p in SKILLS.iterdir() if p.is_dir() and p.name not in {e['name'] for e in entries})
    for name in stale:
        shutil.rmtree(SKILLS / name)
    LOCK.write_text(json.dumps({'note': 'Written by scripts/install_skills.py --refresh. Library skills are byte-for-byte '
                                        'copies of each repository\'s skills/<name> at the commit shown.',
                                'skills': entries}, indent=1) + '\n')
    if stale:
        print('removed:', ', '.join(stale))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dest', type=Path, nargs='?', help='where to install, e.g. RUN_DIR/.agents/skills')
    ap.add_argument('--global', dest='global_', action='store_true', help='install to ~/.agents/skills')
    ap.add_argument('--refresh', action='store_true', help="re-import library skills from each repository's main")
    ap.add_argument('--libraries', type=Path, help='folder of local library clones to read main from')
    a = ap.parse_args()
    if a.refresh:
        refresh(a.libraries.expanduser() if a.libraries else None)
    if a.global_:
        install(Path.home() / '.agents' / 'skills')
    if a.dest:
        install(a.dest)
    if not (a.refresh or a.global_ or a.dest):
        ap.error('give DEST, --global or --refresh')


if __name__ == '__main__':
    main()
