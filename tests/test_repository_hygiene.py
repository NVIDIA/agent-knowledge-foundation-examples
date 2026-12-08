# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evidence must be committed whole: no ignore rule may hide a file under evals/*/evidence."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / '.git').exists() or not shutil.which('git'), reason='needs a git checkout')
def test_no_evidence_file_is_ignored():
    hidden = subprocess.run(['git', 'ls-files', '--others', '--ignored', '--exclude-standard', '--', 'evals'],
                            cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    hidden = [p for p in hidden if '/evidence/' in p and '__pycache__' not in p]
    assert not hidden, f'ignored evidence (an ignore rule such as runs/ or outputs/ hides it): {hidden[:5]}'
