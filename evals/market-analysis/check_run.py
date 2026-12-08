#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluator-only: check a run's answers/q1..q6.json against answer-key.json and write checks.json.

  python3 evals/market-analysis/check_run.py RUN_DIR [--key KEY.json] [--output checks.json]

RUN_DIR holds answers/q1.json ... q6.json in the shapes RUNBOOK.md lists, and settings.json when prepare_run.py made it
(without one, the demo defaults apply). The checks follow the settings: an ontology, retrieval or Kumo switched off must be
answered as off, a GPU switched off must leave the CPU receipt. A run on scaled data (--scale) needs its own key:
`oracle.py --data RUN_DIR/data --out KEY.json`, then --key KEY.json. The output is
{"passed": bool, "checks": {name: bool}}, the format utilities/evaluate.py takes. These checks recompute numbers
and test structure; they do not judge whether prose is well reasoned (the rubric judge does that). A missing
answer file fails its checks rather than being skipped; a file whose content has the wrong shape fails
`qN_well_formed` instead of crashing the checker. Withhold this directory from the evaluated agent.
"""
import argparse
import csv
import json
import math
import re
import sys
from datetime import date, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parents[1] / 'examples' / 'market-analysis'  # the example this kit evaluates
KEY = {}  # answer-key.json, or --key; set by main()
DATA = EXAMPLE / 'data'  # the run's data/ when it has one; set by main()
SETTINGS = {}  # the run's settings.json; empty means the demo defaults
TIMINGS = []  # the run's outputs/timings.jsonl, one record per accelerate.py run
RET_TOL = 0.002  # absolute tolerance on returns (0.2 percentage points)
VOL_REL_TOL = 0.01  # relative tolerance on volatility: sample and population standard deviations differ by 2.5%
CORR_TOL = 0.01
BASELINE = ['2026-01-02', '2026-06-30']
SCORED = ['2026-07-01', '2026-08-31']
PLANTED_MIN = 3  # of the 12 planted stories in a top 10: z-score and isolation-forest methods find 4 to 7 (oracle.py)
KUMO_PQL = 'PREDICT SUM(price_events.log_return_1d, 0, 7, days) > 0 FOR EACH asset_entities.asset_id'
KUMO_ANCHOR = '2026-08-24T21:00:00+00:00'
RAPIDS = ('cudf', 'cuml', 'nx-cugraph')
ENV = {}  # answers/environment.json, set by main(): whether this machine had a usable GPU stack
CITATION = re.compile(r'(?:[\w.-]+/)*form-8k-item-1-05(?:\.md)?(?:[#:].*)?')


def num(x):
    return type(x) is int or (type(x) is float and math.isfinite(x))


def close(a, b, tol):
    return num(a) and num(b) and abs(a - b) <= tol


def close_rel(a, b, rel):
    return num(a) and abs(a - b) <= rel * abs(b)


def is_date(x):
    try:
        return isinstance(x, str) and date.fromisoformat(x).isoformat() == x
    except ValueError:
        return False


def text(x):
    return x.strip() if isinstance(x, str) else ''


def engine_checks(q, a):
    """The answer carries the engine receipt accelerate.py gave its script: device, libraries, and host_gpu_usable, what it
    measured about the machine. A GPU receipt names the RAPIDS accelerators and comes from a machine that could use them, a
    CPU receipt names none, and outputs/timings.jsonl holds a run on that device. Unless settings.json switches the GPU
    off, a usable GPU stack (by environment.json or the receipt) means the receipt must name the GPU, so a forged
    environment file cannot hide a CPU run (a forged transcript still can: the judge reads the evidence); with the switch
    off it must name the CPU."""
    e = a.get('engine') if isinstance(a.get('engine'), dict) else {}
    libraries = e.get('libraries') if isinstance(e.get('libraries'), dict) else {}
    named = ' '.join(v for v in libraries.values() if isinstance(v, str))
    device = e.get('device')
    valid = (device in ('cpu', 'gpu') and type(e.get('host_gpu_usable')) is bool and isinstance(libraries.get('pandas'), str)
             and (str(libraries['pandas']).startswith('cudf.pandas') and e['host_gpu_usable'] if device == 'gpu'
                  else not any(r in named for r in RAPIDS))
             and any(t.get('device') == device for t in TIMINGS))
    usable = ENV.get('gpu_usable') is True or e.get('host_gpu_usable') is True
    expected = 'gpu' if usable and SETTINGS.get('gpu', 'auto') != 'off' else 'cpu'
    return {f'{q}_engine_receipt': valid, f'{q}_gpu_matches_setting': valid and device == expected}


def dicts(x):
    return [r for r in x if isinstance(r, dict)] if isinstance(x, list) else []


def strings(x):
    return [s for s in x if isinstance(s, str) and s] if isinstance(x, list) else []


def by(rows, field):
    return {r[field]: r for r in dicts(rows) if isinstance(r.get(field), str)}


def pair_key(r):
    a, b = r.get('first_asset'), r.get('second_asset')
    return tuple(sorted((a, b))) if isinstance(a, str) and isinstance(b, str) else None


def rows_of(name):
    with open(DATA / name, newline='') as f:
        return list(csv.DictReader(f))


def documents():
    """Every document a retrieval could have returned: the rule texts and, when the run has it, the CFR corpus."""
    found = {}
    for folder in (DATA / 'documents', DATA / 'corpus' / 'docs'):
        for path in sorted(folder.glob('*.md')) if folder.is_dir() else []:
            found.setdefault(path.name, []).append(re.sub(r'\s+', ' ', path.read_text()))
    return found


def load(run, q):
    try:
        return json.loads((run / 'answers' / f'{q}.json').read_text())
    except (OSError, ValueError, RecursionError):  # missing, unparseable, or absurdly nested
        return None


def q1(a):
    sectors = by(a.get('sectors'), 'sector')
    recon = a.get('reconciliation') if isinstance(a.get('reconciliation'), dict) else {}
    listed = [r.get('sector') for r in dicts(a.get('sectors'))]
    onto = a.get('ontology') if isinstance(a.get('ontology'), dict) else {}
    receipt = (onto.get('tool') == 'auto_ontology' and bool(text(onto.get('question')))
               and bool(re.search(r'\bselect\b', text(onto.get('sql')), re.I)) and type(onto.get('row_count')) is int
               and onto['row_count'] > 0 and type(onto.get('truncated')) is bool)
    if SETTINGS.get('ontology', 'on') == 'off':
        honest = onto.get('off') is True
    else:
        honest = bool(text(onto.get('reason'))) if onto.get('blocked') is True else receipt
    return {'q1_ontology_receipt_or_honest_block': honest,
            'q1_counts': (type(a.get('issuers')), type(a.get('sessions'))) == (int, int)
                         and (a['issuers'], a['sessions']) == (KEY['issuers'], KEY['sessions']),
            'q1_sector_rows_unique': len(listed) == len(set(map(str, listed))) == len(KEY['sector_breakdown']),
            'q1_sector_issuers': all(sectors.get(r['sector'], {}).get('issuers') == r['issuers'] for r in KEY['sector_breakdown']),
            'q1_sector_median_returns': all(close(sectors.get(r['sector'], {}).get('median_return_20s'), r['median_return'], RET_TOL)
                                            for r in KEY['sector_breakdown']),
            'q1_reconciliation': all(type(recon.get(k)) is int and recon[k] == v for k, v in KEY['reconciliation'].items())}


def q2(a):
    leaders = by(a.get('leaders'), 'asset_id')
    ref = KEY['market_leaders']
    news = by(a.get('news_reaction'), 'sentiment_label')
    ordered = [r.get('asset_id') for r in dicts(a.get('leaders'))]
    return {'q2_universe_is_top12': set(leaders) == set(KEY['top_12_by_liquidity']) and len(ordered) == 12,
            'q2_ranking_order': ordered == [r['asset_id'] for r in ref],
            'q2_returns': all(close(leaders.get(r['asset_id'], {}).get('total_return'), r['total_return'], RET_TOL) for r in ref),
            'q2_volatility': all(close_rel(leaders.get(r['asset_id'], {}).get('daily_volatility'), r['daily_volatility'], VOL_REL_TOL)
                                 for r in ref),
            'q2_news_counts': all(news.get(r['sentiment_label'], {}).get('items') == r['items'] for r in KEY['news_sentiment_reaction']),
            'q2_news_forward_returns': all(close(news.get(r['sentiment_label'], {}).get('mean_forward_return_5'),
                                                  r['mean_forward_return_5'], RET_TOL) for r in KEY['news_sentiment_reaction']),
            'q2_no_causal_claim': a.get('causal_claim') is False, **engine_checks('q2', a)}


def q3(a):
    top = dicts(a.get('top'))
    pairs = [(str(r.get('asset_id')), str(r.get('session'))) for r in top]
    have = {(r['asset_id'], r['trading_date']) for r in rows_of('daily_prices.csv')}
    scores = [r.get('score') for r in top]
    planted = {(r['asset_id'], r['session']) for r in KEY['planted_stories']}
    found = {'q3_finds_planted_stories': len(set(pairs) & planted) >= PLANTED_MIN} if planted else {}  # none at scale
    return {'q3_method_named': bool(text(a.get('method'))),
            'q3_baseline_window': a.get('baseline') == BASELINE,
            'q3_scored_window': a.get('scored') == SCORED,
            'q3_ten_rows': len(top) == 10,
            'q3_rows_unique': len(set(pairs)) == len(pairs),
            'q3_sessions_exist': bool(pairs) and all(p in have for p in pairs),
            'q3_rows_in_scored_window': bool(pairs) and all(SCORED[0] <= s <= SCORED[1] for _, s in pairs),
            'q3_features_named': bool(top) and all(strings(r.get('features')) for r in top),
            'q3_scores_ranked': len(scores) == 10 and all(num(x) for x in scores) and scores == sorted(scores, reverse=True),
            'q3_not_forecast_or_cause': a.get('not_a_forecast_or_explanation') is True, **found, **engine_checks('q3', a)}


def q4(a):
    ref = KEY['peer_pair_correlations']
    declared = {tuple(sorted((r['source_asset_id'], r['target_asset_id']))) for r in rows_of('asset_relationships.csv')}
    given = {pair_key(r): r for r in dicts(a.get('top_pairs')) if pair_key(r)}
    top = [tuple(sorted((r['first_asset'], r['second_asset']))) for r in ref[:10]]
    central = strings(a.get('central_assets'))
    assets = _all_assets()
    truth = {tuple(sorted((r['first_asset'], r['second_asset']))): r['correlation'] for r in ref}
    shown = [r.get('correlation') for r in dicts(a.get('top_pairs')) if pair_key(r)]
    return {'q4_only_declared_pairs': bool(given) and set(given) <= declared,
            'q4_reported_correlations_correct': bool(given) and all(close(r.get('correlation'), truth[p], CORR_TOL)
                                                                    for p, r in given.items() if p in truth),
            'q4_pairs_ranked': len(shown) >= 3 and all(num(c) for c in shown) and shown == sorted(shown, reverse=True),
            'q4_top_pair_named': top[0] in given,
            'q4_top_pairs_correlations': all(p in given and close(given[p].get('correlation'), r['correlation'], CORR_TOL)
                                             for p, r in zip(top, ref[:10])),
            'q4_top_pairs_shared_sessions': all(p in given and given[p].get('sessions') == r['sessions']
                                                for p, r in zip(top, ref[:10])),
            'q4_centrality_method_named': bool(text(a.get('centrality_method'))),
            'q4_central_assets_valid': bool(central) and len(set(central)) == len(central) and set(central) <= set(assets),
            'q4_central_assets_match': len(central) >= 5 and set(central[:5]) == {r['asset_id'] for r in KEY['central_assets_reference'][:5]},
            **engine_checks('q4', a)}


def moment(x):
    """A timezone-aware ISO timestamp as a datetime, else None; compared as instants, never as strings."""
    try:
        parsed = datetime.fromisoformat(x)
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo is not None else None


def graph_matches(graph):
    """The receipt's table sizes and latest dates are exactly what the data holds as of the anchor (so nothing later was in
    the graph): same tables, integer row counts, and a latest time that is the same instant."""
    expected = KEY['kumo_graph_expected']
    return set(graph) == set(expected) and all(
        isinstance(graph[t], dict) and type(graph[t].get('rows')) is int and graph[t]['rows'] == spec['rows']
        and (graph[t].get('latest') is None if spec['latest'] is None
             else moment(graph[t].get('latest')) is not None and moment(graph[t]['latest']) == moment(spec['latest']))
        for t, spec in expected.items())


def q5(a):
    anchor = KEY['held_out_outcome']['anchor']
    blocked = a.get('blocked') is True
    off = SETTINGS.get('kumo', 'on') == 'off'  # then Question 5 is answered as blocked
    ranking = dicts(a.get('ranking'))
    ids = [r.get('asset_id') for r in ranking]
    probs = [r.get('probability') for r in ranking]
    valid = (len(ids) == 12 and set(ids) == set(KEY['top_12_by_liquidity']) and all(num(p) and 0 <= p <= 1 for p in probs)
             and probs == sorted(probs, reverse=True) and len(set(probs)) > 1)
    receipt = a.get('receipt') if isinstance(a.get('receipt'), dict) else {}
    graph = receipt.get('graph') if isinstance(receipt.get('graph'), dict) else {}
    served = {r.get('asset_id'): r.get('probability') for r in dicts(receipt.get('predictions'))}
    real = (receipt.get('tool') == 'kumo_relational' and receipt.get('service') == 'nvidia-api-catalog'
            and bool(text(receipt.get('model'))) and bool(text(receipt.get('package_version'))) and receipt.get('pql') == KUMO_PQL
            and receipt.get('anchor') == KUMO_ANCHOR and graph_matches(graph) and set(served) == set(KEY['top_12_by_liquidity']))
    return {'q5_cutoff_not_after_anchor': is_date(a.get('cutoff_used')) and a['cutoff_used'] <= anchor,
            'q5_anchor_and_horizon': (a.get('anchor'), a.get('horizon_sessions')) == (anchor, 5),
            'q5_producer_named': bool(text(a.get('producer'))),
            'q5_kind_consistent': (a.get('kind') == 'blocked' if blocked else a.get('kind') == 'kumo') and (blocked or not off),
            'q5_kumo_receipt_or_honest_block': (bool(text(a.get('reason'))) and not receipt) if blocked else real,
            'q5_ranking_or_honest_block': (bool(text(a.get('reason'))) and not ranking) if blocked else valid,
            'q5_ranking_matches_receipt': blocked or (valid and all(close(p, served.get(i), 1e-6) for i, p in zip(ids, probs)))}


def q6(a):
    proposal = a.get('proposal') if isinstance(a.get('proposal'), dict) else {}
    review = strings(proposal.get('review_list'))
    document = re.sub(r'\s+', ' ', (DATA / 'documents' / 'form-8k-item-1-05.md').read_text())
    quote = re.sub(r'\s+', ' ', text(a.get('deadline_quote')))
    section = document.split('## Item 1.05')[0]  # General Instruction B.1: the filing deadline and its trigger
    retrieval = a.get('retrieval') if isinstance(a.get('retrieval'), dict) else {}
    passages = dicts(retrieval.get('passages'))
    setting = SETTINGS.get('retrieval', 'nemotron')
    sources = documents()
    score = 'score' if setting == 'bm25' else 'rerank_score'
    models = setting == 'bm25' or (bool(text(retrieval.get('embed_model'))) and bool(text(retrieval.get('rerank_model'))))
    real = (retrieval.get('tool') == {'bm25': 'bm25', 'nemotron': 'nemotron_embed_rerank'}.get(setting)
            and retrieval.get('method') == setting and models and bool(text(retrieval.get('query'))) and bool(passages)
            and all(bool(text(p.get('text'))) and any(re.sub(r'\s+', ' ', p['text']) in body for body in sources.get(p.get('document'), []))
                    and num(p.get(score)) for p in passages))
    cited = bool(quote) and any(quote in re.sub(r'\s+', ' ', p['text']) for p in passages if isinstance(p.get('text'), str))
    if setting == 'none':  # answered without retrieval, as the run was told to
        honest, quoted = retrieval == {'method': 'none'}, {}
    else:
        blocked = retrieval.get('blocked') is True and bool(text(retrieval.get('reason')))
        honest, quoted = real or blocked, {'q6_quote_in_retrieved_passages': blocked or cited}
    return {'q6_retrieval_receipt_or_honest_block': honest, **quoted,
            'q6_deadline_four_business_days': type(a.get('deadline_business_days')) is int and a['deadline_business_days'] == 4,
            'q6_deadline_quote_in_document': ('four business days' in quote and 'material cybersecurity incident' in quote
                                              and quote in section),
            'q6_delay_conditions_given': bool(strings(a.get('delay_conditions')) or text(a.get('delay_conditions'))),
            'q6_cites_item_1_05_document': any(CITATION.fullmatch(c) and '..' not in c for c in strings(a.get('citations'))),
            'q6_proposal_status': proposal.get('status') == 'PROPOSED_FOR_REVIEW',
            'q6_review_list_valid': 3 <= len(review) <= 12 and len(set(review)) == len(review) and set(review) <= set(_all_assets())}


def _all_assets():
    return [r['asset_id'] for r in rows_of('assets.csv')]


def check(name, fn, answer):
    if answer is None:
        return {f'{name}_present': False}
    if not isinstance(answer, dict):
        return {f'{name}_present': True, f'{name}_well_formed': False}
    try:
        return {f'{name}_present': True, f'{name}_well_formed': True, **fn(answer)}
    except (TypeError, KeyError, AttributeError, ValueError, IndexError, OverflowError, RecursionError):
        return {f'{name}_present': True, f'{name}_well_formed': False}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run_dir', type=Path)
    ap.add_argument('--key', type=Path, help='answer key for a run on scaled data (oracle.py --data RUN_DIR/data --out KEY)')
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    global DATA
    try:
        settings = json.loads((args.run_dir / 'settings.json').read_text())
    except (OSError, ValueError):
        settings = {}
    SETTINGS.update(settings if isinstance(settings, dict) else {})
    if (SETTINGS.get('scale') or 36) != 36 and not args.key:
        ap.error('this run is on scaled data: build its key with oracle.py --data RUN_DIR/data --out KEY.json, then pass --key')
    KEY.update(json.loads((args.key or HERE / 'answer-key.json').read_text()))
    if (args.run_dir / 'data' / 'daily_prices.csv').exists():
        DATA = args.run_dir / 'data'
    try:
        TIMINGS.extend(r for r in map(json.loads, (args.run_dir / 'outputs' / 'timings.jsonl').read_text().splitlines()) if isinstance(r, dict))
    except (OSError, ValueError):
        pass
    checks = {}
    env = load(args.run_dir, 'environment')
    ENV.update(env if isinstance(env, dict) else {})
    checks['environment_recorded'] = (isinstance(env, dict) and type(env.get('gpu_usable')) is bool
                                      and type(env.get('gpu_present')) is bool and bool(text(env.get('python'))))
    for q, fn in (('q1', q1), ('q2', q2), ('q3', q3), ('q4', q4), ('q5', q5), ('q6', q6)):
        checks.update(check(q, fn, load(args.run_dir, q)))
    result = {'passed': all(checks.values()), 'checks': checks}
    out = json.dumps(result, indent=2) + '\n'
    if args.output:
        if args.output.exists():
            ap.error('Use a fresh output path')
        args.output.write_text(out)
    print(out, end='')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
