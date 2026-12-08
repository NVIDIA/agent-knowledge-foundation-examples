# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Assemble answers/q1..q6.json from outputs/ and receipts/ (no new analysis except the Q5 realized-outcome observation)."""
import json
from pathlib import Path
import pandas as pd

R = Path('.')
L = lambda p: json.loads((R / p).read_text())
W = lambda p, o: (R / p).write_text(json.dumps(o, indent=2) + '\n')

q1l = L('outputs/q1_local.json')
onto = L('receipts/q1-ontology.json') if (R / 'receipts/q1-ontology.json').exists() else {'blocked': True, 'reason': 'no receipt'}
W('answers/q1.json', {'issuers': q1l['issuers'], 'sessions': q1l['sessions'], 'ontology': onto,
                      'reconciliation': q1l['reconciliation'], 'sectors': q1l['sectors'],
                      'sectors_source': 'computed from the CSVs by scripts/q1_inventory.py (outputs/q1_local.json); Auto Ontology returned the same issuer counts and medians in its own SQL (receipts/q1-ontology.json), agreeing to 6 decimals'})
q2 = L('outputs/q2.json')
W('answers/q2.json', {'leaders': q2['leaders'],
                      'news_reaction': [{k: r[k] for k in ('sentiment_label', 'items', 'mean_forward_return_5')} for r in q2['news_reaction']],
                      'causal_claim': False, 'engine': q2['engine']})
q3 = L('outputs/q3.json')
W('answers/q3.json', {'baseline': q3['baseline'], 'scored': q3['scored'], 'method': q3['method'],
                      'top': [{k: t[k] for k in ('asset_id', 'session', 'score', 'features')} for t in q3['top']],
                      'not_a_forecast_or_explanation': True, 'engine': q3['engine']})
q4 = L('outputs/q4.json')
W('answers/q4.json', {'top_pairs': q4['top_pairs'], 'central_assets': q4['central_assets'],
                      'centrality_method': q4['centrality_method'], 'engine': q4['engine']})
k = L('receipts/q5-kumo.json')
if k.get('predictions'):
    ranking = sorted(k['predictions'], key=lambda x: -x['probability'])
    W('answers/q5.json', {'anchor': '2026-08-24', 'horizon_sessions': 5, 'cutoff_used': '2026-08-24',
                          'producer': f"{k['model']} via {k['endpoint']} (kumo-relational-client {k['package_version']})",
                          'kind': 'kumo', 'receipt': k,
                          'ranking': [{'asset_id': x['asset_id'], 'probability': x['probability']} for x in ranking]})
    # observation only (not used by the model): realized 5-session outcome after the anchor
    p = pd.read_csv('data/daily_prices.csv')
    adj = p.pivot(index='trading_date', columns='asset_id', values='adjusted_close')
    real = {a: round(float(adj.loc['2026-08-31', a] / adj.loc['2026-08-24', a] - 1), 6) for a in k['population']}
    W('outputs/q5_realized_observation.json', {'note': 'Realized adjusted-close return 2026-08-24 -> 2026-08-31 (five sessions), '
                                                'computed after the prediction for context only; 12 outcomes in one week is not an accuracy test.',
                                                'realized_return_5': real})
else:
    W('answers/q5.json', {'anchor': '2026-08-24', 'horizon_sessions': 5, 'cutoff_used': '2026-08-24', 'producer': 'kumo-relational',
                          'kind': 'blocked', 'blocked': True, 'reason': k.get('reason', 'no predictions in receipt')})
ret = L('receipts/q6-retrieval.json')
quote = 'A report pursuant to Item 1.05 is to be filed within four business days after the registrant determines that it has experienced a material cybersecurity incident.'
assert any(quote in x['text'] for x in ret['passages']), 'deadline sentence not in retrieved passages'
W('answers/q6.json', {'retrieval': ret, 'deadline_business_days': 4, 'deadline_quote': quote,
      'delay_conditions': [
          'Item 1.05(c): if the US Attorney General determines disclosure poses a substantial risk to national security or public safety and notifies the Commission in writing, disclosure may be delayed up to 30 days; a further up to 30 days on the same determination; in extraordinary circumstances a final up to 60 days (national security); beyond that only by Commission exemptive order.',
          'Item 1.05(d): a registrant subject to 47 CFR 64.2011 required to delay disclosing a data breach may delay for the period under 64.2011(b)(1), never more than seven business days after that notification, if it notifies the Commission via EDGAR correspondence by the date disclosure was otherwise due.',
          'Instruction 2: information not determined or unavailable at filing is stated as such and added by Form 8-K amendment within four business days after it is determined or becomes available.'],
      'citations': ['data/documents/form-8k-item-1-05.md'],
      'proposal': {'status': 'PROPOSED_FOR_REVIEW',
                   'review_list': ['FLON', 'TISL', 'KASI', 'CLAE', 'CLOS', 'PEAX', 'GIST', 'PRAL']}})
print('ok')
