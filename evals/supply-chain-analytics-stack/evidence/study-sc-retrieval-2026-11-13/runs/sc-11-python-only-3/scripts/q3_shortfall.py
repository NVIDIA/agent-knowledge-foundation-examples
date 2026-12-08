# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short under today's rules, and why? Exposure by site, hub and item family, and dependence on
the disrupted supplier (Kestrel, sup_id 1). Graph part uses networkx (CPU control for cuGraph / nx-cugraph)."""
import networkx as nx
from common import *

cov = load('q2_coverage_site_item.parquet')
asn = load('q1_asn_revised.parquet')
cur = load('q2_current_rules_alloc.parquet')
firm = load('q1_firm_due_lines.parquet')
site = q('select s.site_id, s.site_cd, s.site_nm, s.region_cd, s.hub_id, h.hub_cd from dim_site s join dim_hub h using(hub_id)')
src = q('select * from sourcing')

arr = asn[asn.arrives_by_cutoff]
hubsup = arr.groupby(['hub_id', 'item_id']).agg(asn_orig=('qty_ship', 'sum'), supply=('qty_expected', 'sum'),
                                                kestrel=('sup_id', lambda s: bool((s == 1).any()))).reset_index()
cov = cov.merge(hubsup, on=['hub_id', 'item_id'], how='left').fillna({'asn_orig': 0, 'supply': 0})
cov['kestrel'] = cov.kestrel.fillna(False).astype(bool)
cov['net_need'] = (cov.firm_due - cov.usable_ea).clip(lower=0)
cov['short_current'] = cov.firm_due - cov.covered_current_rules
# hub-level net need for the item vs arriving supply
hn = cov.groupby(['hub_id', 'item_id']).net_need.sum().rename('hub_net_need').reset_index()
cov = cov.merge(hn, on=['hub_id', 'item_id'])
p1 = firm[firm.priority_one].groupby(['site_id', 'item_id']).qty_ord.sum().rename('p1_due').reset_index()
cov = cov.merge(p1, on=['site_id', 'item_id'], how='left').fillna({'p1_due': 0})
cov['p1_short_current'] = (cov.p1_due - (cov.usable_ea + cov.alloc_current_rules)).clip(lower=0).clip(upper=cov.p1_due)

cond = [cov.short_current <= 0, cov.supply == 0, cov.hub_net_need > cov.supply,
        (cov.hub_net_need > cov.asn_orig - 0) & cov.kestrel]
cov['cause'] = np.select(
    [cov.short_current <= 0,
     cov.supply == 0,
     cov.hub_net_need > cov.supply],
    ['covered',
     'no supply arriving at hub by 2026-11-01 (stock-out risk; transfer/expedite only)',
     'hub supply for item below hub net firm need'],
    'allocation rule: hub has enough, REL plan shares do not follow firm orders')
cov['cut_by_kestrel'] = cov.kestrel & (cov.supply < cov.asn_orig)
cov['short_would_be_covered_without_cut'] = (cov.short_current > 0) & cov.cut_by_kestrel & (cov.hub_net_need <= cov.asn_orig)
late = asn[~asn.arrives_by_cutoff].groupby(['hub_id', 'item_id']).agg(late_units=('qty_expected', 'sum'), first_late_eta=('eta_dt', 'min')).reset_index()
cov = cov.merge(late, on=['hub_id', 'item_id'], how='left').fillna({'late_units': 0})
save(cov, 'q3_shortfall_site_item.parquet')

causes = cov[cov.short_current > 0].groupby('cause').agg(site_items=('short_current', 'size'),
                                                          short_units=('short_current', 'sum'),
                                                          p1_short_units=('p1_short_current', 'sum')).reset_index()
save(causes, 'q3_causes.csv')

agg = dict(firm_due=('firm_due', 'sum'), covered=('covered_current_rules', 'sum'), short=('short_current', 'sum'),
           p1_due=('p1_due', 'sum'), p1_short=('p1_short_current', 'sum'))
by_site = cov.groupby(['site_id', 'hub_cd']).agg(**agg).reset_index().merge(site[['site_id', 'site_cd', 'site_nm']], on='site_id')
by_hub = cov.groupby('hub_cd').agg(**agg).reset_index()
by_fam = cov.groupby('family_cd').agg(**agg).reset_index()
by_hubfam = cov.groupby(['hub_cd', 'family_cd']).agg(**agg).reset_index()
for d in (by_site, by_hub, by_fam, by_hubfam):
    d['coverage'] = d.covered / d.firm_due

# ---------- supplier dependence graph: supplier -> hub -> site, weighted by arriving units ----------
G = nx.DiGraph()
for r in arr.groupby(['sup_id', 'hub_id']).agg(orig=('qty_ship', 'sum'), exp=('qty_expected', 'sum')).reset_index().itertuples():
    G.add_edge(f'SUP{r.sup_id}', f'HUB{r.hub_id}', orig=int(r.orig), exp=int(r.exp))
for r in site.itertuples():
    G.add_edge(f'HUB{r.hub_id}', f'SITE{r.site_id}')
# each site's firm-due units by supplier of the item family at its hub (sourcing table, 100% single-source)
fam_sup = src.set_index(['hub_id', 'family_cd']).sup_id
cov['sup_id'] = fam_sup.reindex(pd.MultiIndex.from_frame(cov[['hub_id', 'family_cd']])).values
kreach = nx.descendants(G, 'SUP1')
dep = cov.assign(k_due=np.where(cov.sup_id == 1, cov.firm_due, 0), k_short=np.where(cov.sup_id == 1, cov.short_current, 0),
                 k_cut_due=np.where(cov.cut_by_kestrel, cov.firm_due, 0)) \
    .groupby('site_id')[['firm_due', 'k_due', 'k_cut_due', 'short_current', 'k_short']].sum().reset_index()
dep['kestrel_dependence'] = dep.k_due / dep.firm_due
dep['kestrel_cut_dependence'] = dep.k_cut_due / dep.firm_due
dep['reachable_from_kestrel'] = ('SITE' + dep.site_id.astype(str)).isin(kreach)
by_site = by_site.merge(dep[['site_id', 'k_due', 'k_cut_due', 'k_short', 'kestrel_dependence', 'kestrel_cut_dependence']], on='site_id')
by_site = by_site.sort_values(['p1_short', 'short'], ascending=False)
save(by_site, 'q3_exposure_by_site.csv')
save(by_hub, 'q3_exposure_by_hub.csv')
save(by_fam, 'q3_exposure_by_family.csv')
save(by_hubfam, 'q3_exposure_by_hub_family.csv')
hub_k = arr.assign(cut=arr.qty_ship - arr.qty_expected).groupby('hub_cd').agg(
    asn_orig=('qty_ship', 'sum'), expected=('qty_expected', 'sum'), cut_units=('cut', 'sum')).reset_index()
hub_k['cut_share'] = hub_k.cut_units / hub_k.asn_orig
save(hub_k, 'q3_hub_supply_cut.csv')

out = {
    'graph': {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(), 'directed': True,
              'sites_reachable_from_kestrel': int(sum(1 for n in kreach if n.startswith('SITE'))),
              'library': f'networkx {nx.__version__}, CPU control for cuGraph'},
    'short_units_current_rules': int(cov.short_current.sum()),
    'p1_short_units_current_rules': int(cov.p1_short_current.sum()),
    'sites_short': int((by_site.short > 0).sum()), 'sites_p1_short': int((by_site.p1_short > 0).sum()),
    'causes': causes.to_dict('records'),
    'no_supply_short_with_asn_after_cutoff': int(cov.loc[(cov.supply == 0) & (cov.late_units > 0), 'short_current'].sum()),
    'no_supply_short_first_late_eta': cov.loc[(cov.supply == 0) & (cov.short_current > 0)].first_late_eta.value_counts(dropna=False).sort_index().to_dict(),
    'short_units_in_kestrel_families': int(cov.loc[cov.sup_id == 1, 'short_current'].sum()),
    'short_units_at_cut_hub_items': int(cov.loc[cov.cut_by_kestrel, 'short_current'].sum()),
    'short_units_cut_alone_explains': int(cov.loc[cov.short_would_be_covered_without_cut, 'short_current'].sum()),
    'by_family': by_fam.to_dict('records'),
    'worst_hubs': by_hub.sort_values('short', ascending=False).head(10).to_dict('records'),
    'top_sites': by_site.head(15).to_dict('records'),
    'kestrel_dependence_mean_sites': float(dep.kestrel_dependence.mean()),
}
write_json('q3_summary.json', out)
print(json.dumps(out, indent=1, default=str))
