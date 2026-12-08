#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record the toolchain versions on the sandbox host (runtime spike SP-01, scenario S-SP-0).

  python3 evals/cyber-exposure-triage/spike/record_versions.py --output evals/cyber-exposure-triage/evidence/spike/versions.json

Runs one version or status command per required tool (OpenShell, Pi, NeMo Relay and its Pi integration, Node, Python
3.12, Docker, the NVIDIA driver and GPU, the CDI spec, the kernel and its LSM list) and writes what each printed. A
tool that is not installed is recorded as missing with the error text; nothing is substituted and the file is written
either way, so a missing tool is a named blocker, not a crash. Exit status is 1 when any required tool is missing.
Standard library only; reads no environment variable values and prints none.
"""
import argparse
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

CHECKS = [
    # name, argv, required
    ('openshell', ['openshell', '--version'], True),
    ('openshell_status', ['openshell', 'status'], False),
    ('pi', ['pi', '--version'], True),
    ('nemo_relay', ['nemo-relay', '--version'], True),
    ('nemo_relay_doctor_pi', ['nemo-relay', 'doctor', 'pi'], True),
    ('node', ['node', '--version'], True),
    ('python3.12', ['python3.12', '--version'], True),
    ('docker', ['docker', '--version'], True),
    ('docker_server', ['docker', 'version', '--format', '{{.Server.Version}}'], False),
    ('nvidia_smi', ['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], True),
    ('nvidia_ctk_cdi_list', ['nvidia-ctk', 'cdi', 'list'], False),
    ('kernel', ['uname', '-r'], True),
]
LSM_PATH = Path('/sys/kernel/security/lsm')


def run(argv, timeout=120):
    exe = shutil.which(argv[0])
    if exe is None:
        return {'argv': argv, 'missing': True, 'error': f'{argv[0]} not found on PATH'}
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {'argv': argv, 'executable': exe, 'missing': False, 'error': f'timed out after {timeout}s'}
    out = (proc.stdout or '').strip()
    err = (proc.stderr or '').strip()
    rec = {'argv': argv, 'executable': exe, 'missing': False, 'exit_status': proc.returncode,
           'output': out.splitlines()[:40]}
    if err:
        rec['stderr'] = err.splitlines()[:20]
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()

    results = {}
    missing = []
    for name, argv, required in CHECKS:
        rec = run(argv)
        rec['required'] = required
        results[name] = rec
        if required and (rec.get('missing') or rec.get('exit_status') not in (0, None)):
            missing.append(name)
        print(f"{name:24s} {'MISSING' if rec.get('missing') else 'exit ' + str(rec.get('exit_status'))}"
              f"  {(rec.get('output') or [rec.get('error', '')])[0] if (rec.get('output') or rec.get('error')) else ''}")

    lsm = LSM_PATH.read_text().strip() if LSM_PATH.exists() else None
    results['landlock'] = {'lsm_list': lsm, 'present': bool(lsm and 'landlock' in lsm.split(',')),
                           'note': 'OpenShell needs Landlock ABI 3 or newer (kernel 6.2+)'}
    if not results['landlock']['present']:
        missing.append('landlock')

    record = {
        'tool': 'record_versions.py',
        'task': 'SP-01',
        'scenario': 'S-SP-0',
        'recorded_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'host': {'platform': platform.platform(), 'machine': platform.machine(), 'node': platform.node()},
        'checks': results,
        'missing': missing,
        'pass': not missing,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=1) + '\n')
    print(f"wrote {args.output}  pass={record['pass']}  missing={missing}")
    return 0 if record['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
