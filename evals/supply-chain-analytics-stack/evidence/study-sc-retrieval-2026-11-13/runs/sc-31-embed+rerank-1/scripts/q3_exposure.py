# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short, and why?

Exposure = firm-due shortfall at need-by when the current rule (equal split) is applied to what actually arrives
(q2 case B). Each short unit is attributed to a cause by counterfactuals on identical stock and orders:
  no_in_time_supply : hub-item has no ASN arriving by 2026-11-01 (split: ASN lands 11-02..11-07 / no ASN at all)
  supplier_cut      : extra shortfall vs. the plan as written (pre-notice quantities)
  allocation_rule   : extra shortfall of equal split vs. a need-based split of the same arriving units
  supply_short      : remaining shortfall that even a need-based split cannot cover
Supplier dependence uses a supplier->hub->site graph (networkx, CPU control for cuGraph).
"""
import networkx as nx
import numpy as np
import pandas as pd

from alloc_eval import coverage, equal_split, load_position, plan_sites, waterfall
from common import DISRUPTED_SUP, OUT, pandas_backend, read, write_csv, write_json

BACKEND = pandas_backend()


def main():
    pos = load_position()
    sites = plan_sites(2)
    asn = pd.read_csv(OUT / 'q1_asn_expected.csv')
    hub, site, src = read('dim_hub'), read('dim_site'), read('sourcing')
    ai = asn[asn.arrives_in_time].groupby(['hub_id', 'item_id'], as_index=False).agg(
        asn_units=('qty_ship', 'sum'), expected_units=('qty_expected', 'sum'))
    late = asn[~asn.arrives_in_time].groupby(['hub_id', 'item_id'], as_index=False).eta_dt.min()

    A = coverage(sites.rename(columns={'qty_alloc': 'units'}), pos)
    B = coverage(equal_split(ai.rename(columns={'expected_units': 'units_in'}), sites), pos)
    req = pos.copy()
    W = coverage(waterfall(ai.rename(columns={'expected_units': 'units_in'}), req, ['firm_due_priority', 'firm_due']), pos)

    k = ['site_id', 'item_id']
    d = B[k + ['hub_id', 'family_cd', 'firm_due', 'firm_due_priority', 'stock', 'units', 'short_firm', 'short_priority']].copy()
    d = d.merge(A[k + ['short_firm']].rename(columns={'short_firm': 'short_A'}), on=k)
    d = d.merge(W[k + ['short_firm']].rename(columns={'short_firm': 'short_W'}), on=k)
    d = d.merge(ai[['hub_id', 'item_id']].assign(in_time=True), how='left').merge(late, how='left')
    d['in_time'] = d.in_time.notna()
    d['no_in_time_supply'] = np.where(~d.in_time, d.short_firm, 0)
    d['no_supply_late_asn'] = np.where(~d.in_time & d.eta_dt.notna(), d.short_firm, 0)
    d['no_supply_no_asn'] = np.where(~d.in_time & d.eta_dt.isna(), d.short_firm, 0)
    reach = np.where(d.in_time, d.short_firm, 0)
    d['supplier_cut'] = np.where(d.in_time, (d.short_firm - d.short_A).clip(lower=0), 0)
    d['allocation_rule'] = np.where(d.in_time, np.minimum((d.short_firm - d.short_W).clip(lower=0), reach - d.supplier_cut), 0)
    d['supply_short'] = reach - d.supplier_cut - d.allocation_rule
    short = d[d.short_firm > 0].copy()
    write_csv(short.drop(columns=['in_time']), 'q3_short_site_items.csv', BACKEND)

    causes = ['no_supply_late_asn', 'no_supply_no_asn', 'supplier_cut', 'allocation_rule', 'supply_short']

    # supplier dependence graph: supplier -> hub (family edges, expected in-time units) -> site (firm-due units)
    G = nx.DiGraph()
    ae = asn[asn.arrives_in_time].groupby(['sup_id', 'hub_id'], as_index=False).agg(
        asn=('qty_ship', 'sum'), exp=('qty_expected', 'sum'), families=('family_cd', lambda x: sorted(set(x))))
    for r in ae.itertuples():
        G.add_edge(f'S{r.sup_id}', f'H{r.hub_id}', families=r.families, asn=int(r.asn), exp=int(r.exp))
    for r in site.itertuples():
        G.add_edge(f'H{r.hub_id}', f'X{r.site_id}')
    kestrel_hubs = sorted(int(h[1:]) for h in G.successors(f'S{DISRUPTED_SUP}'))
    hub_dep = []
    for h in range(1, 31):
        ins = [(u, G[u][f'H{h}']) for u in G.predecessors(f'H{h}')]
        tot_a = sum(e['asn'] for _, e in ins)
        tot_e = sum(e['exp'] for _, e in ins)
        k_a = sum(e['asn'] for u, e in ins if u == f'S{DISRUPTED_SUP}')
        k_e = sum(e['exp'] for u, e in ins if u == f'S{DISRUPTED_SUP}')
        hub_dep.append({'hub_id': h, 'suppliers_in_time': len(ins), 'kestrel_share_of_asn_pct': round(100 * k_a / tot_a, 1),
                        'kestrel_units_asn': k_a, 'kestrel_units_expected': k_e, 'units_lost': k_a - k_e,
                        'inbound_cut_pct': round(100 * (tot_a - tot_e) / tot_a, 1)})
    hub_dep = pd.DataFrame(hub_dep).merge(hub[['hub_id', 'hub_cd']])
    sole = src.groupby(['hub_id', 'family_cd']).sup_id.nunique()
    kes_fams = sorted(src[src.sup_id == DISRUPTED_SUP].family_cd.unique())
    sites_reaching_kestrel = sum(1 for n in nx.descendants(G, f'S{DISRUPTED_SUP}') if n.startswith('X'))

    # site-level dependence: share of the site's firm due in Kestrel families; units lost from the plan
    sd = pos.groupby('site_id').agg(firm_due=('firm_due', 'sum'), stock=('stock', 'sum'))
    sd['firm_due_kestrel_fam'] = pos[pos.family_cd.isin(kes_fams)].groupby('site_id').firm_due.sum()
    lost = A.groupby('site_id').units.sum() - B.groupby('site_id').units.sum()
    sd['plan_units_lost_to_cut'] = lost
    agg = d.groupby('site_id')[['short_firm', 'short_priority'] + causes].sum()
    sd = sd.join(agg).fillna(0).join(site.set_index('site_id')[['site_cd', 'hub_id']])
    sd['firm_cov_pct'] = (100 * (1 - sd.short_firm / sd.firm_due.where(sd.firm_due > 0))).round(1)
    sd['kestrel_fam_share_of_firm_pct'] = (100 * sd.firm_due_kestrel_fam / sd.firm_due.where(sd.firm_due > 0)).round(1)
    sd = sd.reset_index().sort_values(['short_priority', 'short_firm'], ascending=False)
    write_csv(sd, 'q3_site_exposure.csv', BACKEND)

    hubx = d.groupby('hub_id')[['firm_due', 'short_firm', 'short_priority'] + causes].sum().reset_index().merge(hub_dep)
    hubx['firm_cov_pct'] = (100 * (1 - hubx.short_firm / hubx.firm_due)).round(2)
    famx = d.groupby('family_cd')[['firm_due', 'short_firm', 'short_priority'] + causes].sum().reset_index()
    famx['firm_cov_pct'] = (100 * (1 - famx.short_firm / famx.firm_due)).round(2)
    famx['kestrel_sourced'] = famx.family_cd.isin(kes_fams)
    hf = d.groupby(['hub_id', 'family_cd'])[['firm_due', 'short_firm', 'supplier_cut']].sum().reset_index()
    write_csv(hubx, 'q3_hub_exposure.csv', BACKEND)
    write_csv(hf, 'q3_hub_family_exposure.csv', BACKEND)

    # priority accounts
    fl = pd.read_csv(OUT / 'q1_firm_lines.csv')
    pr = fl[fl.priority].merge(d[k + ['short_priority', 'in_time']], on=k, how='left')
    out = {
        'backend': BACKEND + '; networkx ' + nx.__version__ + ', CPU control for cuGraph',
        'basis': 'current rule (equal split, plan v3 REL) applied to expected arrivals; firm due R/STD <= 2026-11-02',
        'totals': {c: int(d[c].sum()) for c in ['firm_due', 'short_firm', 'short_priority'] + causes},
        'site_items_short': int((d.short_firm > 0).sum()), 'sites_short': int((sd.short_firm > 0).sum()),
        'sites_with_priority_short': int((sd.short_priority > 0).sum()),
        'by_family': famx.to_dict('records'),
        'hub_kestrel_dependence': hub_dep.to_dict('records'),
        'kestrel': {'families': kes_fams, 'hubs_supplied_in_time': kestrel_hubs,
                    'sites_downstream': sites_reaching_kestrel,
                    'single_source_hub_families': int((sole == 1).sum()), 'hub_families': int(len(sole)),
                    'hubs_cut_by_notice': sorted(hub_dep.loc[hub_dep.units_lost > 0, 'hub_id'].tolist())},
        'top_sites': sd.head(15).to_dict('records'),
        'graph': {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(), 'directed': True,
                  'policy': 'one supplier->hub edge per pair carrying summed in-time ASN/expected units and its family list; hub->site edges from dim_site; no isolates dropped'},
    }
    write_json('q3_exposure.json', out)
    print(out['totals'], out['site_items_short'], out['sites_short'], out['sites_with_priority_short'])
    print(famx.to_string())
    print(hubx.sort_values('short_firm', ascending=False).head(8).to_string())


if __name__ == '__main__':
    main()
