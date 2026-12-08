# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan do? Current plan = highest-version REL plan (SOP-114)."""
import pandas as pd

from alloc_lib import K, coverage, current_rule
from common import OUT, backend, read, write_json


def main():
    plans, lines, site, item = read('alloc_plan'), read('alloc_line'), read('dim_site'), read('dim_item')
    rel = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
    pid = int(rel.plan_id)
    pl = lines[lines.plan_id == pid][K + ['qty_alloc']]
    asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
    stock = pd.read_parquet(OUT / 'q1_usable_stock.parquet')
    firm = pd.read_parquet(OUT / 'q1_firm_due.parquet')
    w = asn[asn.arrives_in_window]
    sup_orig = w[['hub_id', 'item_id', 'qty_ship', 'family_cd', 'sup_id']].rename(columns={'qty_ship': 'supply'})
    sup_rev = w[['hub_id', 'item_id', 'qty_expected', 'family_cd', 'sup_id']].rename(columns={'qty_expected': 'supply'})

    # plan vs the ASN quantities it was built on
    ph = pl.merge(site[['site_id', 'hub_id']], on='site_id').groupby(['hub_id', 'item_id'], as_index=False).qty_alloc.sum()
    j = ph.merge(asn[['hub_id', 'item_id', 'qty_ship', 'qty_expected', 'eta_dt', 'sup_id']], on=['hub_id', 'item_id'], how='left')
    plan_check = {'plan_id': pid, 'version': int(rel.version), 'created_ts': rel.created_ts,
                  'other_plans_ignored': plans[plans.plan_id != pid].to_dict('records'),
                  'lines': len(pl), 'units': int(pl.qty_alloc.sum()), 'sites': int(pl.site_id.nunique()),
                  'items': int(pl.item_id.nunique()), 'hub_items': len(ph),
                  'hub_items_equal_original_asn_qty': int((j.qty_alloc == j.qty_ship).sum()),
                  'units_planned_above_revised_supply': int((j.qty_alloc - j.qty_expected).clip(lower=0).sum()),
                  'kestrel_hub_items_overcommitted': int(((j.qty_alloc > j.qty_expected) & (j.sup_id == 1)).sum()),
                  'in_window_hub_items_not_in_plan': int(len(w) - len(ph)),
                  'in_window_units_not_in_plan_expected': int(w.merge(ph, on=['hub_id', 'item_id'], how='left')
                                                              .query('qty_alloc.isna()').qty_expected.sum())}

    # cases
    stock_only = pd.DataFrame({'site_id': pd.Series(dtype='int64'), 'item_id': pd.Series(dtype='int64'), 'units': pd.Series(dtype='int64')})
    as_written = pl.rename(columns={'qty_alloc': 'units'})
    scaled = current_rule(pl, sup_rev, site)
    scaled.to_parquet(OUT / 'q2_current_rule_alloc.parquet', index=False)
    res = []
    for label, a in [('stock only (no inbound)', stock_only),
                     ('REL plan as written (assumes original ASN qty; not deliverable for Kestrel lines)', as_written),
                     ('REL plan shares applied to revised arrivals (current rule)', scaled)]:
        f, tot = coverage(a.astype({'units': 'int64'}), stock, firm, label)
        res.append(tot)
        if label.startswith('REL plan shares'):
            f.to_parquet(OUT / 'q2_coverage_current_rule.parquet', index=False)
    # by site and item for the current-rule case
    f = pd.read_parquet(OUT / 'q2_coverage_current_rule.parquet').merge(site[['site_id', 'hub_id']], on='site_id') \
        .merge(item[['item_id', 'family_cd']], on='item_id')
    f.groupby(['site_id', 'item_id'])[['firm_due', 'usable_ea', 'units', 'covered', 'short']].sum() \
        .reset_index().to_csv(OUT / 'q2_coverage_by_site_item.csv', index=False)
    fam = f.groupby('family_cd')[['firm_due', 'covered', 'short']].sum()
    fam['coverage_pct'] = (100 * fam.covered / fam.firm_due).round(2)
    alloc_fam = scaled.merge(item[['item_id', 'family_cd']], on='item_id').groupby('family_cd').units.sum()
    write_json('q2_current_plan.json', {'backend': backend(), 'plan': plan_check, 'coverage_cases': res,
                                        'current_rule_by_family': fam.join(alloc_fam).reset_index().to_dict('records'),
                                        'current_rule_units_allocated': int(scaled.units.sum()),
                                        'revised_in_window_supply': int(sup_rev.supply.sum()),
                                        'files': ['outputs/q2_current_rule_alloc.parquet', 'outputs/q2_coverage_by_site_item.csv']})
    for r in res:
        print(r)
    print(plan_check)


if __name__ == '__main__':
    main()
