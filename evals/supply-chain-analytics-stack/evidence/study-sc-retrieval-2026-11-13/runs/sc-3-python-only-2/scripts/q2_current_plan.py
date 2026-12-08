# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan (highest-version REL) do, and its projected firm-due coverage."""
import pandas as pd
from common import *

d = load_core()
site, item, asn, alloc = d['site'], d['item'], d['asn'], d['alloc'].copy()
rel = d['rel']
alloc = alloc.merge(site[['site_id', 'hub_id', 'hub_cd']]).merge(item[['item_id', 'family_cd']])
arr = asn[asn.arrives_by].groupby(['hub_id', 'item_id'], as_index=False).agg(
    qty_asn=('qty_ship', 'sum'), qty_expected=('qty_expected', 'sum'), sup_id=('sup_id', 'first'))
hub_alloc = alloc.groupby(['hub_id', 'item_id'], as_index=False).qty_alloc.sum()
recon = hub_alloc.merge(arr, on=['hub_id', 'item_id'], how='outer', indicator=True)
recon_stats = {'plan_hub_items': int(len(hub_alloc)), 'arriving_hub_items': int(len(arr)),
               'match': recon._merge.value_counts().to_dict(),
               'plan_equals_original_asn_qty': int((recon.qty_alloc == recon.qty_asn).sum()),
               'plan_exceeds_expected_supply_hub_items': int((recon.qty_alloc > recon.qty_expected).sum()),
               'plan_overcommit_units': int((recon.qty_alloc - recon.qty_expected).clip(lower=0).sum())}

# Current rule applied to what will actually arrive: keep REL site shares, scale to expected qty (largest remainder)
alloc = alloc.merge(arr[['hub_id', 'item_id', 'qty_expected']], on=['hub_id', 'item_id'], how='left')
alloc['alloc_rel_scaled'] = largest_remainder(alloc, ['hub_id', 'item_id'], 'qty_alloc', 'qty_expected')
assert (alloc.groupby(['hub_id', 'item_id']).alloc_rel_scaled.sum().values ==
        alloc.groupby(['hub_id', 'item_id']).qty_expected.first().values).all()

n = site_item_needs(d).merge(alloc[['site_id', 'item_id', 'qty_alloc', 'alloc_rel_scaled']], on=['site_id', 'item_id'], how='outer').fillna(0)
n = n.merge(site[['site_id', 'hub_id', 'hub_cd']]).merge(item[['item_id', 'family_cd']])
for col, tag in [('qty_alloc', 'as_written'), ('alloc_rel_scaled', 'after_cut')]:
    cp, co = coverage(n, col)
    n[f'cov_p_{tag}'], n[f'cov_o_{tag}'] = cp, co
n['firm'] = n.firm_priority + n.firm_other
n['short_after_cut'] = n.firm - n.cov_p_after_cut - n.cov_o_after_cut
n['short_as_written'] = n.firm - n.cov_p_as_written - n.cov_o_as_written
n['short_stock_only'] = (n.firm - n.usable_ea).clip(lower=0)

def summ(g):
    return pd.Series({'firm_priority': g.firm_priority.sum(), 'firm_other': g.firm_other.sum(),
                      'plan_as_written': g.qty_alloc.sum(), 'plan_after_cut': g.alloc_rel_scaled.sum(),
                      'cov_priority_after_cut': g.cov_p_after_cut.sum(), 'cov_other_after_cut': g.cov_o_after_cut.sum(),
                      'short_stock_only': g.short_stock_only.sum(), 'short_as_written': g.short_as_written.sum(),
                      'short_after_cut': g.short_after_cut.sum(),
                      'fill_rate_after_cut': (g.cov_p_after_cut.sum() + g.cov_o_after_cut.sum()) / max(g.firm.sum(), 1),
                      'priority_fill_after_cut': g.cov_p_after_cut.sum() / max(g.firm_priority.sum(), 1)})

fam = n.groupby('family_cd').apply(summ, include_groups=False).reset_index()
tot = summ(n)
site_plan = alloc.groupby(['site_id', 'family_cd']).agg(as_written=('qty_alloc', 'sum'), after_cut=('alloc_rel_scaled', 'sum')).reset_index()
write_csv('q2_plan_lines.csv', alloc[['site_id', 'hub_cd', 'item_id', 'family_cd', 'qty_alloc', 'qty_expected', 'alloc_rel_scaled']])
write_csv('q2_site_item_coverage.csv', n)
write_csv('q2_coverage_by_family.csv', fam)
write_csv('q2_plan_by_site_family.csv', site_plan)
write_json('q2_summary.json', {'plan': rel.to_dict(), 'reconciliation': recon_stats, 'total': tot.to_dict(),
                               'site_items_short_after_cut': int((n.short_after_cut > 0).sum()),
                               'site_items_short_as_written': int((n.short_as_written > 0).sum()),
                               'sites_short_after_cut': int(n[n.short_after_cut > 0].site_id.nunique()),
                               'firm_site_items_without_plan_line': int(((n.firm > 0) & (n.qty_alloc == 0)).sum()),
                               'rule': 'REL v3 lines sum to 100% of original ASN qty per hub-item (ETA<=11-01); after-cut view keeps REL site shares and scales to expected qty'})
print(recon_stats); print(fam.to_string()); print(tot)
