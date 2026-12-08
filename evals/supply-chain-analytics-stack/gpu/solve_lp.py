#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Solve the allocation LP that benchmark.py saved beside its result, with cuOpt or HiGHS, and check the optimum against HiGHS's.

  python3 evals/supply-chain-analytics-stack/gpu/solve_lp.py RESULT.lp.npz [--result RESULT.json] [--solver cuopt|highs] [--json OUT.json] [--time-limit S]

RESULT.lp.npz is what benchmark.py writes with np.savez_compressed: c, the COO triplets of A_ub and A_eq (A_ub_row,
A_ub_col, A_ub_val, A_eq_row, A_eq_col, A_eq_val), b_ub, b_eq, lb, ub and shape (one element, the variable count).
The problem is min c.x s.t. A_ub x <= b_ub, A_eq x = b_eq, lb <= x <= ub; ub may hold inf.

--solver cuopt (the default) runs the LP through cuOpt's Python DataModel API, written to the cuOpt 26.x API
(checked against the v26.10.01 sources: cuopt.linear_programming.DataModel with set_csr_constraint_matrix,
set_constraint_lower_bounds / set_constraint_upper_bounds, set_objective_coefficients, set_variable_lower_bounds /
set_variable_upper_bounds; SolverSettings.set_parameter('time_limit', S); linear_programming.Solve(model, settings);
Solution.get_termination_reason / get_primal_objective / get_solve_time). The two constraint groups become one CSR
matrix with per-row lower and upper bounds (-inf..b_ub for <=, b_eq..b_eq for =). When cuopt does not import the
script exits with the install hint; pass --solver highs to solve the same arrays with scipy.optimize.linprog
(method='highs') instead, so the script can be checked without a GPU and the two solvers compared on identical input.

With --result (default: the .json beside the .lp.npz, when it exists) the solved objective is compared with the HiGHS
objective stored under stages.allocation_lp.digest.objective; they agree within a relative 1e-6 (absolute 1e-6 near
zero). Exit 1 when they disagree or the solve did not reach an optimum, 2 when the requested solver is unavailable.
--json writes a receipt: solver, version, variables, constraints, status, objective, solve_s, reference_objective,
agrees. One readable line always goes to stdout.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, vstack

REL_TOL = {'highs': 1e-6, 'cuopt': 1e-4}  # cuOpt's default LP path (PDLP, concurrent with dual simplex) stops at 1e-4
INSTALL_HINT = ("cuopt is not installed: pip install --extra-index-url=https://pypi.nvidia.com cuopt-cu12 "
                "(or cuopt-cu13) on a machine with an NVIDIA GPU, or pass --solver highs")
HIGHS_STATUS = {0: 'Optimal', 1: 'IterationLimit', 2: 'PrimalInfeasible', 3: 'DualInfeasible', 4: 'NumericalError'}


def load_lp(path):
    """The saved arrays as a dict: c, A_ub and A_eq as scipy CSR, b_ub, b_eq, lb, ub, n."""
    with np.load(path) as z:
        n = int(z['shape'][0])
        a_ub = coo_matrix((z['A_ub_val'], (z['A_ub_row'], z['A_ub_col'])), shape=(len(z['b_ub']), n)).tocsr()
        a_eq = coo_matrix((z['A_eq_val'], (z['A_eq_row'], z['A_eq_col'])), shape=(len(z['b_eq']), n)).tocsr()
        return {'c': np.asarray(z['c'], dtype='float64'), 'A_ub': a_ub, 'b_ub': np.asarray(z['b_ub'], dtype='float64'),
                'A_eq': a_eq, 'b_eq': np.asarray(z['b_eq'], dtype='float64'),
                'lb': np.asarray(z['lb'], dtype='float64'), 'ub': np.asarray(z['ub'], dtype='float64'), 'n': n}


def stack_constraints(a_ub, b_ub, a_eq, b_eq):
    """One CSR matrix (inequality rows first, then equality rows) with per-row lower and upper bounds, plus the
    equivalent rhs and row types ('L' for <=, 'E' for =) that the row-type form of the cuOpt API takes."""
    a = vstack([a_ub, a_eq], format='csr')
    b_ub, b_eq = np.asarray(b_ub, dtype='float64'), np.asarray(b_eq, dtype='float64')
    lower = np.r_[np.full(len(b_ub), -np.inf), b_eq]
    upper = np.r_[b_ub, b_eq]
    row_types = np.array(['L'] * len(b_ub) + ['E'] * len(b_eq))
    return a, lower, upper, upper.copy(), row_types


def solve_highs(lp, time_limit):
    import scipy
    from scipy.optimize import linprog
    options = {'time_limit': time_limit} if time_limit is not None else {}
    t = time.perf_counter()
    res = linprog(lp['c'], A_ub=lp['A_ub'], b_ub=lp['b_ub'], A_eq=lp['A_eq'], b_eq=lp['b_eq'],
                  bounds=np.column_stack([lp['lb'], lp['ub']]), method='highs', options=options)
    solve_s = time.perf_counter() - t
    return {'solver': 'highs', 'version': f'scipy {scipy.__version__}', 'status': HIGHS_STATUS.get(int(res.status), str(res.status)),
            'objective': float(res.fun) if res.status == 0 else None, 'solve_s': solve_s}


def solve_cuopt(lp, time_limit):
    import cuopt
    from cuopt import linear_programming
    a, lower, upper, rhs, row_types = stack_constraints(lp['A_ub'], lp['b_ub'], lp['A_eq'], lp['b_eq'])
    model = linear_programming.DataModel()
    model.set_csr_constraint_matrix(a.data.astype('float64'), a.indices.astype('int32'), a.indptr.astype('int32'))
    model.set_constraint_lower_bounds(lower)
    model.set_constraint_upper_bounds(upper)
    model.set_constraint_bounds(rhs)  # the rhs and row-type form too; the API gives the lower/upper bounds priority
    model.set_row_types(row_types)
    model.set_objective_coefficients(lp['c'])
    model.set_variable_lower_bounds(lp['lb'])
    model.set_variable_upper_bounds(lp['ub'])
    model.set_maximize(False)
    settings = linear_programming.SolverSettings()
    if time_limit is not None:
        settings.set_parameter('time_limit', float(time_limit))
    t = time.perf_counter()
    sol = linear_programming.Solve(model, settings)
    wall_s = time.perf_counter() - t
    reason = sol.get_termination_reason()
    status = str(getattr(reason, 'name', reason)).rsplit('.', 1)[-1]  # an enum member or its name
    solve_s = sol.get_solve_time()
    return {'solver': 'cuopt', 'version': getattr(cuopt, '__version__', 'unknown'), 'status': status,
            'objective': float(sol.get_primal_objective()) if status == 'Optimal' else None,
            'solve_s': float(solve_s) if solve_s is not None else wall_s}


def reference_objective(result_path):
    """The HiGHS optimum benchmark.py stored under the allocation_lp stage, or None."""
    stages = json.loads(Path(result_path).read_text()).get('stages', {})
    return stages.get('allocation_lp', {}).get('digest', {}).get('objective')


def agrees(objective, reference, tolerance=REL_TOL['highs']):
    """Relative TOLERANCE, with the same absolute floor near zero."""
    if objective is None or reference is None:
        return False
    return abs(objective - reference) <= tolerance * max(1.0, abs(reference))


def cuopt_available():
    try:
        import cuopt  # noqa: F401
    except ImportError:
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('npz', type=Path, help='RESULT.lp.npz written by benchmark.py')
    ap.add_argument('--result', type=Path, help='RESULT.json holding the HiGHS objective (default: beside the npz)')
    ap.add_argument('--solver', choices=['cuopt', 'highs'], default='cuopt')
    ap.add_argument('--json', type=Path, help='write the receipt here')
    ap.add_argument('--time-limit', type=float, help='solver time limit in seconds')
    a = ap.parse_args()
    if a.solver == 'cuopt' and not cuopt_available():
        print(INSTALL_HINT, file=sys.stderr)
        return 2
    lp = load_lp(a.npz)
    out = (solve_cuopt if a.solver == 'cuopt' else solve_highs)(lp, a.time_limit)
    out.update(variables=lp['n'], constraints=int(lp['A_ub'].shape[0] + lp['A_eq'].shape[0]))
    result = a.result if a.result else default_result(a.npz)
    out['reference_objective'] = reference_objective(result) if result and result.exists() else None
    out['agrees'] = agrees(out['objective'], out['reference_objective'], REL_TOL[a.solver]) if out['reference_objective'] is not None else None
    out['solve_s'] = round(out['solve_s'], 4)
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + '\n')
    print(describe(out))
    if out['objective'] is None:
        return 1
    return 0 if out['agrees'] in (True, None) else 1


def default_result(npz):
    """RESULT.json for RESULT.lp.npz."""
    name = npz.name
    stem = name[:-len('.lp.npz')] if name.endswith('.lp.npz') else npz.stem
    return npz.with_name(stem + '.json')


def describe(out):
    line = f"{out['solver']} ({out['version']}): {out['status']}, objective {out['objective']}, {out['solve_s']} s, " \
           f"{out['variables']} variables, {out['constraints']} constraints"
    if out['reference_objective'] is None:
        return line + '; no HiGHS reference'
    return line + f"; HiGHS reference {out['reference_objective']} {'agrees' if out['agrees'] else 'DISAGREES'}"


if __name__ == '__main__':
    sys.exit(main())
