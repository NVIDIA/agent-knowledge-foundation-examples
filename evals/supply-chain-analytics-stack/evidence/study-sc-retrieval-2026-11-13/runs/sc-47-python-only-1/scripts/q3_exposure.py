# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short under today's plan, and why; exposure by site, hub, family; dependence on Kestrel.

Graph step: supplier -> hub -> site flow network (networkx, CPU control for cuGraph) to measure each site's
share of planned inbound units that originate at the disrupted supplier."""
import networkx as nx
import numpy as np
import pandas as pd
from common import OUT, DISRUPTED_SUP, backend, sql, write_json

BK_DF = backend('cuDF')
BK_G = f'networkx {nx.__version__}, CPU control for cuGraph'

site = sql("select site_id, site_cd, hub_id from dim_site")
hub = sql("select hub_id, hub_cd from dim_hub")
item = sql("select item_id, family_cd from dim_item")
cov = pd.read_csv(OUT / 'q2_due_coverage_site_item.csv')
plan = pd.read_csv(OUT / 'q2_current_plan_lines.csv')
asn = pd.read_csv(OUT / 'q1_asn_planning.csv')

# ---- reason codes for firm-due shortfalls -------------------------------------------------------------
late = asn[~asn['arrives_by_cutoff']].groupby(['hub_id', 'item_id'], as_index=False)['qty_planning'].sum().rename(columns={'qty_planning': 'late_asn_qty'})
cov = cov.merge(late, on=['hub_id', 'item_id'], how='left').fillna({'late_asn_qty': 0})
cov['short_actual'] = cov['firm_due'] - cov['covered_feasible']
cov['cut_loss'] = cov['covered_as_written'] - cov['covered_feasible']
cond = [
    cov['short_actual'] <= 0,
    (cov['qty_alloc'] == 0) & (cov['late_asn_qty'] > 0),
    (cov['qty_alloc'] == 0),
    cov['cut_loss'] > 0,
]
cov['reason'] = np.select(cond, ['covered', 'no_receipt_by_cutoff_late_asn', 'no_inbound_for_hub_item',
                                 'kestrel_cut_reduced_plan'], default='plan_share_below_firm_due')
cov['kestrel_family'] = cov['family_cd'].isin(['FRAME', 'SENSOR'])
cov.to_csv(OUT / 'q3_site_item_exposure.csv', index=False)
reasons = cov[cov['short_actual'] > 0].groupby('reason').agg(site_items=('site_id', 'size'), short_units=('short_actual', 'sum')).reset_index()

# ---- graph: supplier -> hub -> site, weighted by arriving units (original ASN = pre-cut dependence) -------
arr = asn[asn['arrives_by_cutoff']]
G = nx.DiGraph()
sh = arr.groupby(['sup_id', 'hub_id']).agg(orig=('qty_ship', 'sum'), plan=('qty_planning', 'sum')).reset_index()
for r in sh.itertuples():
    G.add_edge(f'sup:{r.sup_id}', f'hub:{r.hub_id}', orig=float(r.orig), plan=float(r.plan))
# hub -> site edge weight = planned (as-written) units by supplier of the item family
fam_sup = arr.groupby(['hub_id', 'item_id'])['sup_id'].first().reset_index()
p = plan.merge(fam_sup, on=['hub_id', 'item_id'], how='left')
hs = p.groupby(['hub_id', 'site_id', 'sup_id']).agg(written=('qty_alloc', 'sum'), actual=('alloc_feasible', 'sum')).reset_index()
for r in hs.groupby(['hub_id', 'site_id'])[['written', 'actual']].sum().reset_index().itertuples():
    G.add_edge(f'hub:{r.hub_id}', f'site:{r.site_id}', written=float(r.written), actual=float(r.actual))
k_reach = {n for n in nx.descendants(G, f'sup:{DISRUPTED_SUP}') if n.startswith('site:')}
k_hubs = sorted(int(n.split(':')[1]) for n in G.successors(f'sup:{DISRUPTED_SUP}'))
cut_hubs = sorted(sh[(sh.sup_id == DISRUPTED_SUP) & (sh.plan < sh.orig)]['hub_id'].astype(int).tolist())
dep = hs.assign(k=lambda d: np.where(d['sup_id'] == DISRUPTED_SUP, d['written'], 0)).groupby('site_id').agg(
    inbound_written=('written', 'sum'), inbound_actual=('actual', 'sum'), kestrel_written=('k', 'sum')).reset_index()
dep['kestrel_dependence'] = dep['kestrel_written'] / dep['inbound_written']
dep['inbound_lost_to_cut'] = dep['inbound_written'] - dep['inbound_actual']

# ---- site / hub / family rollups ----------------------------------------------------------------------
st = cov.groupby('site_id').agg(firm_due=('firm_due', 'sum'), covered=('covered_feasible', 'sum'), short=('short_actual', 'sum'),
                                cut_loss=('cut_loss', 'sum'), short_site_items=('short_actual', lambda s: int((s > 0).sum()))).reset_index()
st = site.merge(st, on='site_id', how='left').merge(dep, on='site_id', how='left').fillna(0)
st['coverage_pct'] = np.where(st['firm_due'] > 0, 100 * st['covered'] / st['firm_due'].where(st['firm_due'] > 0), np.nan)
st['hub_cut_by_kestrel'] = st['hub_id'].isin(cut_hubs)
st = st.merge(hub, on='hub_id')
st.sort_values('short', ascending=False).to_csv(OUT / 'q3_site_exposure.csv', index=False)

hb = st.groupby(['hub_id', 'hub_cd', 'hub_cut_by_kestrel']).agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'),
     inbound_written=('inbound_written', 'sum'), inbound_lost_to_cut=('inbound_lost_to_cut', 'sum'),
     kestrel_written=('kestrel_written', 'sum')).reset_index()
hb['coverage_pct'] = 100 * (1 - hb['short'] / hb['firm_due'])
hb['kestrel_dependence'] = hb['kestrel_written'] / hb['inbound_written']
hb.to_csv(OUT / 'q3_hub_exposure.csv', index=False)

hf = cov.groupby(['hub_id', 'family_cd']).agg(firm_due=('firm_due', 'sum'), short=('short_actual', 'sum')).reset_index()
hf.to_csv(OUT / 'q3_hub_family_exposure.csv', index=False)
fam = cov.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), short=('short_actual', 'sum'), cut_loss=('cut_loss', 'sum')).reset_index()
pl_f = p.merge(item, on='item_id').groupby('family_cd').agg(written=('qty_alloc', 'sum'), actual=('alloc_feasible', 'sum')).reset_index()
fam = fam.merge(pl_f, on='family_cd')

summary = {
    'backend': BK_DF, 'graph_backend': BK_G,
    'graph': {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(), 'directed': True,
              'kestrel_hubs': k_hubs, 'kestrel_hubs_cut_by_notice': cut_hubs, 'sites_reachable_from_kestrel': len(k_reach)},
    'short_reasons': reasons.to_dict('records'),
    'sites_with_firm_shortfall': int((st['short'] > 0).sum()),
    'family': fam.to_dict('records'),
    'hub_top10_short': hb.sort_values('short', ascending=False).head(10).to_dict('records'),
    'cut_vs_uncut_hubs': hb.groupby('hub_cut_by_kestrel')[['firm_due', 'short', 'inbound_written', 'inbound_lost_to_cut']].sum().reset_index().to_dict('records'),
    'site_top15_short': st.sort_values('short', ascending=False).head(15)[['site_id', 'site_cd', 'hub_cd', 'firm_due', 'short', 'coverage_pct',
                                                                         'kestrel_dependence', 'inbound_lost_to_cut']].to_dict('records'),
    'kestrel_dependence_distribution': st.loc[st['inbound_written'] > 0, 'kestrel_dependence'].describe().round(3).to_dict(),
}
# ---- advisory lens: BASE forecast for week of 2026-11-02 net of usable stock (forecast is advisory, not firm) -----
f1 = sql("select site_id, item_id, qty_fcst from fcst_weekly where wk_start = '2026-11-02'")
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
fl = f1.merge(stock, how='left').fillna({'usable_ea': 0}).merge(plan[['site_id', 'item_id', 'qty_alloc', 'alloc_feasible']], how='left').fillna(0)
fl = fl.merge(item, on='item_id').merge(site[['site_id', 'hub_id']], on='site_id')
fl['net_need'] = (fl['qty_fcst'] - fl['usable_ea']).clip(lower=0)
for v in ['qty_alloc', 'alloc_feasible']:
    fl['unmet_' + v] = (fl['net_need'] - fl[v]).clip(lower=0)
fl['kestrel_cut_hub'] = fl['hub_id'].isin(cut_hubs)
lens = fl.groupby(['family_cd', 'kestrel_cut_hub'])[['qty_fcst', 'usable_ea', 'net_need', 'qty_alloc', 'alloc_feasible', 'unmet_qty_alloc', 'unmet_alloc_feasible']].sum().reset_index()
lens.to_csv(OUT / 'q3_base_forecast_lens.csv', index=False)
summary['base_forecast_week1_lens'] = lens.to_dict('records')
write_json('q3_summary.json', summary)
print(lens.to_string())
print(reasons); print(fam); print(hb.sort_values('short', ascending=False).head(8)); print(summary['graph'])
print(summary['cut_vs_uncut_hubs'])
