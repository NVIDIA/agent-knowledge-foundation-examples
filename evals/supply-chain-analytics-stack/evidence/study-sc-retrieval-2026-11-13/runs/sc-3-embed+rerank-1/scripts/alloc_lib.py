# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation model shared by Q4/Q5. LP solved with SciPy HiGHS (CPU control for cuOpt LP); arrays saved for cuOpt.
Decision grain: (site_id, item_id) among sites carrying the item; a site is supplied only by its own hub (dim_site.hub_id).
Priority tiers (need net of usable stock, stock consumed in tier order):
  T1c contract priority-one firm (DOC-05638/02910/05792)  w=10000
  T1m master-data tier P1 firm (dim_customer.tier_cd)      w=1000
  T2  other firm due (R/STD, req_dt<=2026-11-02)           w=100
  T3  forecast week 2026-11-02 (q4 ma13), 4 equal segments w=4,3,2,1 (balances fill across sites)
Any arriving units left after all needs are spread pro rata to forecast (largest remainder) so every arriving unit has a site."""
import numpy as np, pandas as pd, scipy
from scipy.optimize import linprog
from scipy import sparse
from common import OUT, largest_remainder

W = {'t1c': 10000.0, 't1m': 1000.0, 't2': 100.0, 't3a': 4.0, 't3b': 3.0, 't3c': 2.0, 't3d': 1.0}
TIERS = list(W)
SOLVER = f'scipy {scipy.__version__} linprog(method="highs-ds"), CPU control for cuOpt LP'


def build_needs(fcst_col='fcst_point'):
    p = pd.read_csv(OUT / 'q1_site_item_panel.csv')
    p = p[p.fcst_wk_2026_11_02.notna()].copy()  # carried site-items (fcst grain == sales-history grain, 300074 rows)
    fc = pd.read_csv(OUT / 'q4_forecast_2026-11-02.csv')[['site_id', 'item_id', 'fcst_point', 'fcst_p80']]
    p = p.merge(fc, on=['site_id', 'item_id'], how='left', validate='one_to_one')
    assert p.fcst_point.notna().all()
    stock = p.usable_ea.astype(float).values.copy()
    t2_firm = p.firm_due - p.firm_tier_p1 - p.firm_contract_p1
    t1m_firm = p.firm_tier_p1 - 0  # contract accounts are STD in master data, so no overlap
    for col, dem in [('t1c', p.firm_contract_p1), ('t1m', t1m_firm), ('t2', t2_firm), ('t3', np.ceil(p[fcst_col]))]:
        d = dem.astype(float).values
        use = np.minimum(stock, d); stock = stock - use
        p[col] = d - use
    seg = np.ceil(p.t3 / 4)
    rem = p.t3.copy()
    for k in 'abcd':
        p['t3' + k] = np.minimum(seg, rem); rem = rem - p['t3' + k]
    p['stock_left_after_needs'] = stock
    return p.drop(columns='t3').reset_index(drop=True)


def supply_table(asn, qty_col='qty_expected'):
    on = asn[asn.arrives_by_cutoff]
    return on.groupby(['hub_id', 'item_id'], as_index=False)[qty_col].sum().rename(columns={qty_col: 'supply'})


def solve(needs, supply, expedite=None, tag='base', save=False):
    """expedite: dict family -> units available to place at any hub-item of that family (assumption pending confirmation)."""
    n = needs.merge(supply, on=['hub_id', 'item_id'], how='left').fillna({'supply': 0})
    hi = n[['hub_id', 'item_id', 'family_cd']].drop_duplicates().reset_index(drop=True)
    hi = hi.merge(supply, on=['hub_id', 'item_id'], how='left').fillna({'supply': 0})
    hi['row'] = np.arange(len(hi))
    n = n.merge(hi[['hub_id', 'item_id', 'row']], on=['hub_id', 'item_id'])
    N, T = len(n), len(TIERS)
    c = -np.concatenate([np.full(N, W[t]) for t in TIERS])
    ub = np.concatenate([n[t].values for t in TIERS])
    rows = np.tile(n.row.values, T); cols = np.arange(N * T)
    nE = 0; fam_rows = []
    if expedite:
        ex = hi[hi.family_cd.isin(list(expedite))].reset_index(drop=True)
        nE = len(ex)
        c = np.concatenate([c, np.full(nE, 1e-3)])         # tiny cost: do not place expedite units where they add nothing
        ub = np.concatenate([ub, np.full(nE, np.inf)])
        rows = np.concatenate([rows, ex.row.values]); cols = np.concatenate([cols, N * T + np.arange(nE)])
    data = np.ones(len(rows)); data[N * T:] = -1.0
    A = sparse.csr_matrix((data, (rows, cols)), shape=(len(hi), N * T + nE))
    b = hi.supply.values.astype(float)
    if expedite:
        fams = sorted(expedite)
        Af = sparse.csr_matrix((np.ones(nE), ([fams.index(f) for f in ex.family_cd], N * T + np.arange(nE))), shape=(len(fams), N * T + nE))
        A = sparse.vstack([A, Af]).tocsr(); b = np.concatenate([b, [expedite[f] for f in fams]])
    bounds = np.column_stack([np.zeros(len(ub)), ub])
    r = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs-ds')
    if save:
        sparse.save_npz(OUT / f'lp_{tag}_A_ub.npz', A)
        np.savez(OUT / f'lp_{tag}_arrays.npz', c=c, b_ub=b, lb=bounds[:, 0], ub=bounds[:, 1], integrality=np.ones(len(c), dtype=np.int8))
    assert r.status == 0, r.message
    xv = r.x
    frac = float(np.abs(xv - np.round(xv)).max())
    xv = np.round(xv)
    Y = xv[:N * T].reshape(T, N).T
    out = n[['site_id', 'item_id', 'hub_id', 'family_cd', 'usable_ea', 'firm_due', 'firm_contract_p1', 'firm_tier_p1', 'fcst_point', 'supply'] + TIERS].copy()
    for j, t in enumerate(TIERS):
        out['y_' + t] = Y[:, j]
    out['alloc_lp'] = Y.sum(1)
    if expedite:
        ex['expedite_units'] = xv[N * T:]
        out = out.merge(ex[['hub_id', 'item_id', 'expedite_units']], on=['hub_id', 'item_id'], how='left')
    out['expedite_units'] = out.get('expedite_units', pd.Series(0, index=out.index)).fillna(0)
    # spread leftover arriving units (supply + expedite - allocated) pro rata to forecast
    g = out.groupby(['hub_id', 'item_id'])
    out['left'] = (out.supply + out.expedite_units - g.alloc_lp.transform('sum')).round().astype('int64')
    out = largest_remainder(out, ['hub_id', 'item_id'], 'fcst_point', 'left', 'alloc_leftover')
    out['units'] = (out.alloc_lp + out.alloc_leftover).astype('int64')
    receipt = {'tag': tag, 'solver': SOLVER, 'status': int(r.status), 'message': r.message, 'objective': float(r.fun),
               'n_vars': int(len(c)), 'n_cons': int(A.shape[0]), 'max_fractionality_before_rounding': frac,
               'expedite': expedite or {}}
    # independent feasibility checks
    tot = out.groupby(['hub_id', 'item_id']).agg(u=('units', 'sum'), s=('supply', 'first'), e=('expedite_units', 'first'))
    receipt['check_supply_respected'] = bool((tot.u <= tot.s + tot.e + 1e-6).all())
    receipt['check_all_arrivals_assigned_where_sites_exist'] = bool((tot.u == tot.s + tot.e).all())
    receipt['check_nonneg'] = bool((out.units >= 0).all())
    for t in TIERS:
        assert (out['y_' + t] <= out[t] + 1e-6).all()
    receipt['check_tier_caps'] = True
    return out.drop(columns='left'), receipt


def equal_split(needs, supply, extra=None):
    """Today's rule (plan v3 REL): each hub-item's arrivals split equally across carrying sites."""
    n = needs.merge(supply, on=['hub_id', 'item_id'], how='left').fillna({'supply': 0})
    if extra is not None:
        n = n.merge(extra, on=['hub_id', 'item_id'], how='left').fillna({'expedite_units': 0})
        n['supply'] = n.supply + n.expedite_units
    n['supply'] = n.supply.round().astype('int64'); n['one'] = 1
    return largest_remainder(n, ['hub_id', 'item_id'], 'one', 'supply', 'units').drop(columns='one')


def score(df, units_col='units'):
    """Coverage measures, stock consumed in priority order (identical netting for all policies)."""
    t1c = np.minimum(df[units_col], df.t1c); r = df[units_col] - t1c
    t1m = np.minimum(r, df.t1m); r = r - t1m
    t2 = np.minimum(r, df.t2); r = r - t2
    t3need = df.t3a + df.t3b + df.t3c + df.t3d
    t3 = np.minimum(r, t3need)
    firm_net = df.t1c + df.t1m + df.t2
    firm_short = firm_net - (t1c + t1m + t2)
    F = df.firm_due.sum()
    fill3 = (t3 / t3need.replace(0, np.nan))
    return {'firm_due_units': int(F), 'firm_short_units': int(firm_short.sum()), 'firm_coverage_pct': round(100 * (1 - firm_short.sum() / F), 3),
            'firm_short_site_items': int((firm_short > 0).sum()),
            'contract_p1_firm_units': int(df.firm_contract_p1.sum()), 'contract_p1_short_units': int((df.t1c - t1c).sum()),
            'tier_p1_short_units': int((df.t1m - t1m).sum()),
            'forecast_net_need_units': int(t3need.sum()), 'forecast_need_covered_units': int(t3.sum()),
            'forecast_need_coverage_pct': round(100 * t3.sum() / max(t3need.sum(), 1), 3),
            'forecast_fill_site_item_p10_pct': round(100 * float(fill3.quantile(0.10)), 2),
            'units_allocated': int(df[units_col].sum())}
