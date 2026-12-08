# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of what will actually arrive (expected in-window receipts after Kestrel notices).
Tiered fair-share waterfall per hub-item; verified against a continuous LP (SciPy HiGHS, CPU control for cuOpt)."""
import numpy as np
import pandas as pd
import scipy

from alloc_lib import K, TIERS, build_needs, current_rule, lp_check, scorecard, waterfall
from common import OUT, backend, read, write_json


def main():
    site, item, hub = read('dim_site'), read('dim_item'), read('dim_hub')
    stock = pd.read_parquet(OUT / 'q1_usable_stock.parquet')
    firm = pd.read_parquet(OUT / 'q1_firm_due.parquet')
    fcst = pd.read_parquet(OUT / 'q4_forecast.parquet')
    asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
    w = asn[asn.arrives_in_window]
    supply = w[['hub_id', 'item_id']].assign(supply=w.qty_expected.astype('int64'))
    needs = build_needs(stock, firm, fcst, site)
    needs.to_parquet(OUT / 'q4_needs.parquet', index=False)
    alloc, held = waterfall(needs, supply)
    lp = lp_check(needs, supply, save=OUT / 'q4_lp_arrays_for_cuopt.npz')
    wf_tot = {t: int(alloc[f'a_{t}'].sum()) for t in TIERS}
    lp_match = {t: abs(lp['tier_totals'][t] - wf_tot[t]) <= 1e-6 * max(1, wf_tot[t]) + 0.5 for t in TIERS}

    # independent checks
    hi = alloc.groupby(['hub_id', 'item_id']).units.sum()
    chk = supply.set_index(['hub_id', 'item_id']).supply
    assert (hi <= chk.reindex(hi.index)).all()
    assert (alloc.units >= 0).all() and not alloc.duplicated(K).any()
    assert (alloc.merge(site, on='site_id').hub_id_x == alloc.merge(site, on='site_id').hub_id_y).all()

    out = alloc[alloc.units > 0][K + ['units']].sort_values(K)
    out.to_csv(OUT / 'q4_proposed_allocation.csv', index=False)
    alloc.to_parquet(OUT / 'q4_alloc_detail.parquet', index=False)

    plans, lines = read('alloc_plan'), read('alloc_line')
    pl = lines[lines.plan_id == 2][K + ['qty_alloc']]
    cur = current_rule(pl, supply, site)
    cards = [scorecard(cur, needs, firm, stock, 'current rule (REL v3 shares on revised arrivals)'),
             scorecard(alloc, needs, firm, stock, 'proposed tiered fair-share')]
    fam = alloc.merge(item[['item_id', 'family_cd']], on='item_id').merge(hub, on='hub_id')
    by_hf = fam.groupby(['hub_cd', 'family_cd']).units.sum().astype(int)
    by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in by_hf.groupby(level=0)}
    # where the proposal differs most from the current rule
    m = alloc[K + ['hub_id', 'units']].merge(cur[K + ['units']], on=K, how='outer', suffixes=('_prop', '_cur')).fillna(0)
    m['diff'] = m.units_prop - m.units_cur
    write_json('q4_allocation.json', {
        'backend': f'{backend()}; LP: SciPy {scipy.__version__} linprog(method="highs"), CPU control for cuOpt',
        'method': {'rule': 'per hub-item: (0) contract-amendment priority firm net need, (1) master-tier P1 firm net need, '
                           '(2) other firm net need, (3) forecast week 2026-11-02 net need; pro-rata within the tier when '
                           'short (integer largest remainder); leftover pro-rata to forecast',
                   'netting': 'usable stock (status 10, EA) nets tiers in order; no other consumption assumed before arrival',
                   'forecast': 'q4_forecast.parquet fcst_used (OLS trend+cycle where history supports, else mean of last 4 weeks)',
                   'supply': 'in-window ASN quantities after DOC-06881 and DOC-02853 (Kestrel); others per ASN table'},
        'supply_units': int(supply.supply.sum()), 'allocated_units': int(alloc.units.sum()),
        'held_at_hub_units': int(held.held_at_hub.sum()),
        'tier_needs_on_supplied_hub_items': {t: int(alloc[t].sum()) for t in TIERS},
        'tier_needs_all_site_items': {t: int(needs[t].sum()) for t in TIERS},
        'waterfall_tier_totals': wf_tot, 'excess_units': int(alloc.a_excess.sum()),
        'lp_check': lp, 'lp_tier_totals_match_waterfall': lp_match,
        'lp_arrays': 'outputs/q4_lp_arrays_for_cuopt.npz',
        'scorecards': cards, 'site_items_changed_vs_current_rule_gt_0': int((m['diff'].abs() > 0).sum()),
        'units_moved_vs_current_rule': int(m['diff'].abs().sum() / 2),
        'by_hub_family': by_hub_family, 'allocation_file': 'outputs/q4_proposed_allocation.csv', 'rows': len(out)})
    for c in cards:
        print(c)
    print(wf_tot, lp.get('tier_totals'), lp['status'], lp_match, int(held.held_at_hub.sum()))


if __name__ == '__main__':
    main()
