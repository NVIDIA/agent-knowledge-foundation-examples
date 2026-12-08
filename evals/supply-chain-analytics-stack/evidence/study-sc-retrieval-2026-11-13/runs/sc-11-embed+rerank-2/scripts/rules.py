# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Current allocation rule (inferred from REL plan v3): per hub-item, equal split of the hub ASN quantity across the
plan's sites, remainder by largest-remainder (+1 to the first sites). Reapplied to revised supply here."""
import numpy as np
import pandas as pd


def equal_split(lines, supply):
    """lines: site_id,item_id,hub_id (plan's sites); supply: hub_id,item_id,qty -> site_id,item_id,units"""
    m = lines.merge(supply, on=['hub_id', 'item_id'], how='inner').sort_values(['hub_id', 'item_id', 'site_id'])
    n = m.groupby(['hub_id', 'item_id']).site_id.transform('size')
    base = m.qty // n
    rank = m.groupby(['hub_id', 'item_id']).cumcount()
    m['units'] = (base + (rank < (m.qty - base * n))).astype(int)
    return m[['site_id', 'item_id', 'hub_id', 'units']]


def coverage(firm, usable, alloc, key=('site_id', 'item_id')):
    k = list(key)
    x = firm.merge(usable, on=k, how='left').merge(alloc[k + ['units']], on=k, how='left').fillna({'usable_ea': 0, 'units': 0})
    x['covered_stock'] = np.minimum(x.firm_due, x.usable_ea)
    x['covered_total'] = np.minimum(x.firm_due, x.usable_ea + x.units)
    x['short'] = x.firm_due - x.covered_total
    return x
