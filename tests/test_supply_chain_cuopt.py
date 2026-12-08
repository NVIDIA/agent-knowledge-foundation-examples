# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""solve_lp.py: the saved allocation LP through HiGHS (cuOpt when installed) and the comparison with the stored optimum."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'evals/supply-chain-analytics-stack/gpu/solve_lp.py'

# min x0 + 2 x1 + 3 x2  s.t.  x0 <= 1,  x0 + x1 + x2 = 4,  x >= 0, x2 <= 10: optimum x = (1, 3, 0), objective 7
TINY = {'c': np.array([1.0, 2.0, 3.0]),
        'A_ub_row': np.array([0]), 'A_ub_col': np.array([0]), 'A_ub_val': np.array([1.0]), 'b_ub': np.array([1.0]),
        'A_eq_row': np.array([0, 0, 0]), 'A_eq_col': np.array([0, 1, 2]), 'A_eq_val': np.array([1.0, 1.0, 1.0]), 'b_eq': np.array([4.0]),
        'lb': np.zeros(3), 'ub': np.array([np.inf, np.inf, 10.0]), 'shape': np.array([3])}
OPTIMUM = 7.0


def load_module():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('solve_lp', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_lp(tmp_path, reference=None):
    npz = tmp_path / 'RESULT.lp.npz'
    np.savez_compressed(npz, **TINY)
    if reference is not None:
        (tmp_path / 'RESULT.json').write_text(json.dumps(
            {'stages': {'allocation_lp': {'digest': {'variables': 3, 'rows': 2, 'status': 0, 'objective': reference}}}}))
    return npz


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], cwd=ROOT, capture_output=True, text=True,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))


def test_highs_solves_the_saved_arrays_and_writes_the_receipt(tmp_path):
    npz = write_lp(tmp_path)
    receipt = tmp_path / 'out.json'
    r = run(npz, '--solver', 'highs', '--json', receipt)
    assert r.returncode == 0, r.stdout + r.stderr
    out = json.loads(receipt.read_text())
    assert out['solver'] == 'highs' and out['version'].startswith('scipy ')
    assert out['status'] == 'Optimal' and out['objective'] == pytest.approx(OPTIMUM)
    assert out['variables'] == 3 and out['constraints'] == 2 and out['solve_s'] >= 0
    assert out['reference_objective'] is None and out['agrees'] is None  # no RESULT.json beside the npz
    assert 'highs' in r.stdout and 'no HiGHS reference' in r.stdout and r.stdout.count('\n') == 1


def test_matching_reference_beside_the_npz_agrees(tmp_path):
    npz = write_lp(tmp_path, reference=OPTIMUM)
    receipt = tmp_path / 'out.json'
    r = run(npz, '--solver', 'highs', '--json', receipt)
    assert r.returncode == 0, r.stdout + r.stderr
    out = json.loads(receipt.read_text())
    assert out['reference_objective'] == OPTIMUM and out['agrees'] is True
    assert 'agrees' in r.stdout


def test_mismatching_reference_exits_1(tmp_path):
    npz = write_lp(tmp_path, reference=OPTIMUM + 0.5)
    receipt = tmp_path / 'out.json'
    r = run(npz, '--solver', 'highs', '--json', receipt)
    assert r.returncode == 1, r.stdout + r.stderr
    out = json.loads(receipt.read_text())
    assert out['objective'] == pytest.approx(OPTIMUM) and out['agrees'] is False
    assert 'DISAGREES' in r.stdout


def test_explicit_result_path_overrides_the_default(tmp_path):
    npz = write_lp(tmp_path, reference=OPTIMUM + 0.5)  # the one beside the npz disagrees
    other = tmp_path / 'other.json'
    other.write_text(json.dumps({'stages': {'allocation_lp': {'digest': {'objective': OPTIMUM}}}}))
    r = run(npz, '--solver', 'highs', '--result', other)
    assert r.returncode == 0, r.stdout + r.stderr


def test_cuopt_missing_is_a_clean_error(tmp_path):
    if importlib.util.find_spec('cuopt') is not None:
        pytest.skip('cuopt is installed here')
    npz = write_lp(tmp_path)
    r = run(npz, '--solver', 'cuopt')
    assert r.returncode == 2 and 'cuopt' in r.stderr and 'Traceback' not in r.stderr
    r = run(npz)  # cuopt is the default solver
    assert r.returncode == 2 and 'cuopt' in r.stderr and '--solver highs' in r.stderr


def test_stack_constraints_builds_one_matrix_with_row_bounds():
    m = load_module()
    from scipy.sparse import coo_matrix
    a_ub = coo_matrix((TINY['A_ub_val'], (TINY['A_ub_row'], TINY['A_ub_col'])), shape=(1, 3)).tocsr()
    a_eq = coo_matrix((TINY['A_eq_val'], (TINY['A_eq_row'], TINY['A_eq_col'])), shape=(1, 3)).tocsr()
    a, lower, upper, rhs, row_types = m.stack_constraints(a_ub, TINY['b_ub'], a_eq, TINY['b_eq'])
    assert a.shape == (2, 3) and a.format == 'csr'
    assert a.toarray().tolist() == [[1, 0, 0], [1, 1, 1]]
    assert lower.tolist() == [-np.inf, 4.0] and upper.tolist() == [1.0, 4.0]
    assert rhs.tolist() == [1.0, 4.0] and row_types.tolist() == ['L', 'E']
    assert a.indptr.tolist() == [0, 1, 4] and a.indices.tolist() == [0, 0, 1, 2]


def test_agreement_tolerance_is_relative_with_an_absolute_floor():
    m = load_module()
    assert m.agrees(-1000.0, -1000.0 + 5e-4) and not m.agrees(-1000.0, -1000.0 + 2e-3)
    assert m.agrees(0.0, 5e-7) and not m.agrees(0.0, 5e-6)
    assert not m.agrees(None, 1.0)
    assert m.default_result(Path('x/RESULT.lp.npz')) == Path('x/RESULT.json')
