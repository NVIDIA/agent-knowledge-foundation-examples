# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of what will actually arrive (revised ASN qty, ETA <= 2026-11-01), by LP (HiGHS, CPU
control for cuOpt). Compared with current rules (REL v3 shares pro-rated to revised supply) on identical inputs."""
from common import *
from alloc_lib import build_needs, solve, evaluate

firm = load('q1_firm_due_lines.parquet')
usable = load('q1_usable_stock.parquet')
fcst = load('q4_forecast_wk1102.parquet')
asn = load('q1_asn_revised.parquet')
cur = load('q2_current_rules_alloc.parquet')
site = q('select s.site_id, s.site_cd, s.hub_id, h.hub_cd from dim_site s join dim_hub h using(hub_id)')
item = q('select item_id, item_cd, family_cd from dim_item')

needs = build_needs(firm, usable, fcst, site, item)
save(needs, 'q4_needs.parquet', tiers='n1 P1 firm net of stock; n2 other firm net of stock; n3 forecast wk 2026-11-02 net of stock left after firm (advisory)')
supply = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).qty_expected.sum().rename(columns={'qty_expected': 'supply'})

alloc, _, st = solve(needs, supply, tag='q4_base')
assert alloc is not None, st
# keep site/item key completeness: one row per site x item that receives units
alloc = alloc[alloc.units > 0].sort_values(['site_id', 'item_id'])
alloc_csv = alloc[['site_id', 'item_id', 'units']]
alloc_csv.to_csv(OUT / 'q4_proposed_allocation.csv', index=False)
(OUT / 'q4_proposed_allocation.meta.json').write_text(json.dumps({
    'file': 'q4_proposed_allocation.csv', 'rows': len(alloc_csv), 'units': int(alloc_csv.units.sum()),
    'status': 'PROPOSED_FOR_REVIEW', 'backend': f'pandas {pd.__version__} + {st["solver"]}', 'solve': st,
    'supply_basis': 'ASN qty revised by DOC-07593 / DOC-07361, ETA <= 2026-11-01', 'forecast': 'q4_forecast_wk1102.parquet'}, indent=2))

prop_tot, pm = evaluate(needs, alloc, 'proposed (LP)')
cur_tot, cm = evaluate(needs, cur.rename(columns={'alloc_current_rules': 'units'}), 'current rules (REL v3 pro-rated)')
stock_tot, _ = evaluate(needs, pd.DataFrame(columns=['site_id', 'item_id', 'units']), 'stock only')
comp = pd.DataFrame([stock_tot, cur_tot, prop_tot])
save(comp, 'q4_comparison.csv')

fam = item.set_index('item_id').family_cd
hubc = site.drop_duplicates('hub_id').set_index('hub_id').hub_cd
a2 = alloc.assign(family_cd=fam.reindex(alloc.item_id).values, hub_cd=hubc.reindex(alloc.hub_id).values)
by_hf = a2.groupby(['hub_cd', 'family_cd']).units.sum().unstack(fill_value=0)
save(by_hf.reset_index(), 'q4_alloc_by_hub_family.csv', solver=st['solver'])
sup_hf = supply.assign(family_cd=fam.reindex(supply.item_id).values, hub_cd=hubc.reindex(supply.hub_id).values) \
               .groupby(['hub_cd', 'family_cd']).supply.sum().unstack(fill_value=0)
unalloc = int(supply.supply.sum() - alloc.units.sum())

# site-level shortfalls remaining under the proposal (firm)
pm2 = pm.merge(site[['site_id', 'site_cd', 'hub_cd']], on='site_id')
rem = pm2[pm2.firm_short > 0].groupby(['site_id', 'site_cd', 'hub_cd', 'family_cd'])[['firm_short', 'p1_short']].sum().reset_index()
save(rem, 'q4_remaining_firm_short.csv', note='site x family firm shortfall left after proposal; these hub-items have no arriving supply')
p1lines = firm[firm.priority_one].merge(pm[['site_id', 'item_id', 'p1_short']], on=['site_id', 'item_id'])
p1c = p1lines.groupby(['cust_id', 'cust_nm', 'priority_source']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
amended = firm[firm.priority_source == 'contract amendment'].merge(
    pm[['site_id', 'item_id', 'usable_ea', 'units', 'p1_due', 'p1_short']], on=['site_id', 'item_id'])
save(amended, 'q4_amended_p1_orders.csv')

out = {'solve': st, 'comparison': comp.to_dict('records'), 'unallocated_supply_units': unalloc,
       'alloc_rows': len(alloc_csv), 'by_hub_family_total': int(by_hf.values.sum()),
       'supply_by_hub_family_total': int(sup_hf.values.sum()),
       'remaining_firm_short_by_family': rem.groupby('family_cd')[['firm_short', 'p1_short']].sum().reset_index().to_dict('records'),
       'amended_p1_orders': amended[['so_id', 'line_no', 'cust_nm', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'usable_ea', 'units', 'p1_short']].to_dict('records')}
write_json('q4_allocation_summary.json', out)
print(json.dumps(out, indent=1, default=str))
