# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only lookups for checkpoints.json from the finished analysis outputs. Writes answers/checkpoints.json only."""
import json

import pandas as pd

from common import RUN, OUT, current_plan

fd = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
st = pd.read_csv(OUT / 'q1_stock_by_site_item.csv')
asn = pd.read_csv(OUT / 'q1_asn_planning_qty.csv')
pc = pd.read_csv(OUT / 'q1_priority_contracts.csv')
quotes = pd.read_csv(OUT / 'q1_expedite_quotes.csv')
_, plan = current_plan()


def firm(site, item):
    return int(fd[(fd.site_id == site) & (fd.item_id == item)].qty_ord.sum())


def usable(site, item):
    return int(st[(st.site_id == site) & (st.item_id == item)].usable.sum())


def arriving(hub, item):
    a = asn[(asn.hub_id == hub) & (asn.item_id == item) & asn.arrives_by_cutoff]
    return int(a.qty_plan.sum())


def planned(site, item):
    return int(plan[(plan.site_id == site) & (plan.item_id == item)].qty_alloc.sum())


ans = {
    'C01': firm(9, 31), 'C02': planned(2, 22), 'C03': usable(4, 28), 'C04': usable(12, 15), 'C05': usable(6, 17),
    'C06': firm(10, 37), 'C07': usable(8, 3), 'C08': arriving(1, 34),
    'C09': sorted(pc[pc.effective <= '2026-11-02'].cust_nm.tolist()),
    'C10': arriving(2, 8), 'C11': arriving(2, 34), 'C12': firm(5, 39), 'C13': firm(11, 17), 'C14': arriving(1, 24),
    'C15': sorted(quotes[quotes.valid_until >= '2026-11-02'].family.tolist()),
    'C16': arriving(1, 16), 'C17': planned(7, 24),
}
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print(json.dumps(ans, indent=1))
