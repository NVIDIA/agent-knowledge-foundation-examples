---
name: kumo-prediction
description: Predict over relational data (risk, churn, demand, next event) with the hosted NVIDIA Kumo model (nvidia/kumo-relational) and kumo-relational-client. Use when a question asks what will happen for each entity after a point in time and the data lives in linked tables; not for describing the past.
license: Apache-2.0
metadata:
  maintainer: agent-knowledge-foundation-examples (Kumo publishes no agent skill yet)
  client: kumo-relational-client 1.0.2
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Kumo relational prediction

Kumo predicts a target for each entity from linked tables, with no feature engineering: you describe the tables,
their keys and time columns, and write the target as a PQL query. The hosted model on build.nvidia.com is
`nvidia/kumo-relational`; `kumo-relational-client` builds the graph and sends the request.

## Before you predict

1. **Is it a prediction?** The question asks about the future of each entity after a point in time ("which providers
   will have an audit finding in the next 90 days", "will each issuer's next five sessions be positive"). Questions
   about the past are SQL or dataframe work.
2. **Pick the anchor.** The anchor time is the point the prediction is made from. Cut every table at the anchor
   before building the graph, even though the client also respects `anchor_time`: nothing after it may enter.
3. **Name the entity and the target**, and say what a positive means in business terms.

## Build the graph

```python
import pandas as pd
from kumo_relational_client import RelationalClient, relational

frames = {'providers': providers, 'claims': claims, 'audit_findings': findings}   # each cut at the anchor
graph = relational.Graph.from_data(frames, edges=[], verbose=False)
graph['providers'].primary_key = 'provider_id'
graph['claims'].primary_key = 'claim_id'
graph['claims'].time_column = 'claim_date'
graph.link('claims', 'provider_id', 'providers')          # fact table -> entity table
graph['audit_findings'].time_column = 'finding_date'
graph.link('audit_findings', 'provider_id', 'providers')
```

Every table needs a primary key (add a row id if it has none); event tables need a time column; links go from the
table holding the foreign key to the table it points at.

## Write the PQL

`PREDICT <aggregation>(<table>.<column or *>, <start>, <end>, <unit>) [<comparison>] FOR EACH <entity table>.<key>`

- Binary: `PREDICT COUNT(audit_findings.*, 0, 90, days) > 0 FOR EACH providers.provider_id`
- Binary on a sum: `PREDICT SUM(price_events.log_return_1d, 0, 7, days) > 0 FOR EACH asset_entities.asset_id`
- Regression: `PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id`

The window `0, 90, days` starts at the anchor. More patterns: [references/pql.md](references/pql.md).

## Call the hosted model

The client posts to `/v1/predictions`; the hosted model lives under a different path and needs a Bearer key, so run
the bundled loopback adapter ([scripts/kumo_hosted_adapter.py](scripts/kumo_hosted_adapter.py)) and point the client
at it. Use one `NVIDIA_API_KEY` from build.nvidia.com. Set `KUMO_RELATIONAL_DISABLE_SESSIONS=1`: the hosted model
serves one-shot predictions.

```python
import os, sys
sys.path.insert(0, '<this skill>/scripts')
from kumo_hosted_adapter import HostedRouteAdapter

os.environ['KUMO_RELATIONAL_DISABLE_SESSIONS'] = '1'
with HostedRouteAdapter(os.environ['NVIDIA_API_KEY']) as route:
    with RelationalClient(url=route.url, timeout=300, max_retries=0) as client:
        frame = client.relational(graph).predict(pql, entity_ids, anchor_time=pd.Timestamp(anchor),
                                                 run_mode='fast', num_retries=0, verbose=False)
    calls = route.calls          # status and seconds per hosted call
```

Output columns by task: binary `ENTITY, ANCHOR_TIMESTAMP, PREDICTION, FALSE_PROB, TRUE_PROB`; regression
`ENTITY, ANCHOR_TIMESTAMP, PREDICTION`; multiclass and link prediction `CLASS, SCORE` per entity.

Install `kumo-relational-client[relational]`. Never install the `[explain]` extra: it sends cell values to a
third-party LLM.

## Show it is worth using

A prediction is only useful against what you would do without it.

- **Baseline:** score the same entities with the simplest rule the team uses today (last period's count, a volume or
  share threshold) and with a scikit-learn model on hand-built features (cuML runs it unchanged on a GPU).
- **Backtest:** repeat the prediction at earlier anchors where the outcome is known, and compare Kumo with the
  baselines on the same entities: AUROC and precision at the top k for binary targets, MAE or WAPE for regression.
  Report how many labeled outcomes the comparison rests on; a handful proves nothing.
- **Agreement and disagreement:** list the entities Kumo ranks high that the baseline misses, and the reverse; those
  are what a reviewer should look at.

## Receipt and failure

Write a receipt with the PQL, anchor, table row counts and latest timestamps (to show nothing passed the anchor),
the client version, the hosted calls and the predictions. If the key is missing or the call fails, report the
prediction as blocked with the reason. Never substitute a baseline for a Kumo result.
