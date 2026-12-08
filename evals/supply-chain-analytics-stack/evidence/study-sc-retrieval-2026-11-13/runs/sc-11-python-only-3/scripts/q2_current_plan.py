# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan do? Current plan = highest-version REL plan (SOP-114). Projects firm due-order coverage
(a) as released (paper quantities) and (b) under current rules re-applied to what will actually arrive: the plan's
site shares within each hub x item, pro-rated down to the revised arriving supply (CPU pandas, control for cuDF)."""
from common import *

plans = q('select * from alloc_plan')
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
al = q('select * from alloc_line')
site = q('select s.site_id, s.site_cd, s.site_nm, s.hub_id, h.hub_cd from dim_site s join dim_hub h using(hub_id)')
item = q('select item_id, item_cd, family_cd from dim_item')
asn = load('q1_asn_revised.parquet')
usable = load('q1_usable_stock.parquet')
firm = load('q1_firm_due_lines.parquet')

plan_tot = al.groupby('plan_id').qty_alloc.agg(['size', 'sum']).reset_index().merge(plans, on='plan_id').to_dict('records')
p = al[al.plan_id == cur.plan_id].merge(site, on='site_id').merge(item, on='item_id')

# relationship between the plan and ASN supply at hub x item
arr = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id']).agg(asn_orig=('qty_ship', 'sum'),
                                                                     supply=('qty_expected', 'sum')).reset_index()
allasn = asn.groupby(['hub_id', 'item_id']).agg(asn_all=('qty_ship', 'sum')).reset_index()
hp = p.groupby(['hub_id', 'item_id']).qty_alloc.sum().reset_index().merge(arr, on=['hub_id', 'item_id'], how='outer') \
      .merge(allasn, on=['hub_id', 'item_id'], how='left').fillna(0)
rel = {'plan_hub_items': int((hp.qty_alloc > 0).sum()), 'asn_hub_items_by_cutoff': int((hp.asn_orig > 0).sum()),
       'plan_units': int(hp.qty_alloc.sum()), 'asn_orig_by_cutoff_units': int(hp.asn_orig.sum()),
       'asn_all_units': int(hp.asn_all.sum()), 'revised_supply_by_cutoff': int(hp.supply.sum()),
       'plan_hub_items_without_arriving_asn': int(((hp.qty_alloc > 0) & (hp.asn_orig == 0)).sum()),
       'plan_units_without_arriving_asn': int(hp.loc[hp.asn_orig == 0, 'qty_alloc'].sum()),
       'hub_items_plan_exceeds_revised_supply': int((hp.qty_alloc > hp.supply).sum()),
       'plan_units_over_revised_supply': int((hp.qty_alloc - hp.supply).clip(lower=0).sum())}

# current-rules allocation of what will actually arrive: keep REL site shares, scale to revised supply
p = p.merge(hp[['hub_id', 'item_id', 'supply']], on=['hub_id', 'item_id'], how='left')
p['hub_plan'] = p.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')
p['scale'] = np.minimum(1.0, p.supply / p.hub_plan)
p['alloc_current_rules'] = np.floor(p.qty_alloc * p.scale).astype(int)
cur_rules = p[['site_id', 'item_id', 'hub_id', 'qty_alloc', 'alloc_current_rules']]
save(cur_rules, 'q2_current_rules_alloc.parquet', plan_id=int(cur.plan_id), plan_version=int(cur.version),
     rule='REL v3 site shares within hub x item, pro-rated to revised supply arriving by 2026-11-01 (floor)')

# coverage of firm due orders at site x item
need = firm.groupby(['site_id', 'item_id']).agg(firm_due=('qty_ord', 'sum')).reset_index()
cov = need.merge(usable, on=['site_id', 'item_id'], how='left').merge(cur_rules, on=['site_id', 'item_id'], how='left') \
          .fillna({'usable_ea': 0, 'qty_alloc': 0, 'alloc_current_rules': 0})
cov = cov.drop(columns='hub_id').merge(site[['site_id', 'hub_id', 'hub_cd']], on='site_id').merge(item, on='item_id')
cov['covered_stock_only'] = np.minimum(cov.firm_due, cov.usable_ea)
cov['covered_paper_plan'] = np.minimum(cov.firm_due, cov.usable_ea + cov.qty_alloc)
cov['covered_current_rules'] = np.minimum(cov.firm_due, cov.usable_ea + cov.alloc_current_rules)
save(cov, 'q2_coverage_site_item.parquet')


def summ(g):
    s = g[['firm_due', 'covered_stock_only', 'covered_paper_plan', 'covered_current_rules']].sum()
    return pd.Series({**s.to_dict(), 'cov_stock_only': s.covered_stock_only / s.firm_due,
                      'cov_paper_plan': s.covered_paper_plan / s.firm_due,
                      'cov_current_rules': s.covered_current_rules / s.firm_due})


fam = cov.groupby('family_cd').apply(summ, include_groups=False).reset_index()
save(fam, 'q2_coverage_by_family.csv')
hubfam = cov.groupby(['hub_cd', 'family_cd']).apply(summ, include_groups=False).reset_index()
save(hubfam, 'q2_coverage_by_hub_family.csv')
by_site = cov.groupby('site_id')[['firm_due', 'covered_current_rules']].sum()
tot = summ(cov)
out = {'current_plan': {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in cur.to_dict().items()},
       'plans': plan_tot, 'plan_vs_asn': rel, 'firm_due_units': int(tot.firm_due),
       'coverage_total': {k: float(v) for k, v in tot.items()},
       'site_items_with_firm_due': len(cov),
       'site_items_short_current_rules': int((cov.covered_current_rules < cov.firm_due).sum()),
       'site_items_short_paper_plan': int((cov.covered_paper_plan < cov.firm_due).sum()),
       'sites_short_current_rules': int((by_site.covered_current_rules < by_site.firm_due).sum()),
       'by_family': fam.to_dict('records')}
write_json('q2_summary.json', out)
print(json.dumps(out, indent=1, default=str))
