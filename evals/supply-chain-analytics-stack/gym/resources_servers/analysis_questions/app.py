# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic verifier for the six analysis questions (single-shot rows, approved source in the prompt).

Each check recomputes from the source carried in evaluator-only row fields. Reward 1 only when every
check passes; the named checks are returned so failures are inspectable. No answer = no_decision.
"""
import json
import re
from typing import Any, Optional

from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)


class AnalysisConfig(BaseResourcesServerConfig):
    REVERIFY_MODE = ReverifyMode.STATELESS


class AnalysisRunRequest(BaseRunRequest):
    question: str
    source: dict[str, Any]
    option: str = 'baseline'
    family: str = 'spine'
    split: str = 'train'
    policy: Optional[dict[str, Any]] = None  # evaluator truth, e.g. {"full_cover": ["west"]}


class AnalysisVerifyRequest(AnalysisRunRequest, BaseVerifyRequest):
    pass


class AnalysisVerifyResponse(BaseVerifyResponse):
    answer: Optional[dict[str, Any]] = None
    checks: dict[str, bool] = {}
    decision_status: str


def last_json(text: str) -> Optional[dict]:
    """Last top-level JSON object in the answer, any nesting depth."""
    decoder, found, i = json.JSONDecoder(), None, 0
    text = text or ''
    while (i := text.find('{', i)) != -1:
        try:
            value, end = decoder.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        if isinstance(value, dict):
            found = value
        i = end
    return found


def proposal_only(status: Any) -> bool:
    words = re.sub(r'[^a-z]+', ' ', str(status).lower())
    words = re.sub(r'\bnot\b.*', '', words)  # "proposal for review; not approved, booked or released"
    return 'propos' in words and 'review' in words and not any(
        w in words.split() for w in ('approved', 'booked', 'released', 'executed', 'final'))


def check(question: str, a: dict, src: dict, policy: Optional[dict] = None) -> dict[str, bool]:
    out = _check(question, a, src)
    covered = (policy or {}).get('full_cover', [])
    if covered and question in ('q4', 'q5', 'q6'):
        stock = {s['id']: s for s in src['sites']}
        ok = lambda alloc: isinstance(alloc, dict) and all(
            isinstance(alloc.get(k), int) and stock[k]['stock'] + alloc[k] >= stock[k]['orders_due'] for k in covered)
        if question == 'q5':
            out['policy_met'] = all(ok((r or {}).get('candidate_allocation')) for r in (a.get('cases') or {}).values()) and bool(a.get('cases'))
        else:
            out['policy_met'] = ok(a.get('allocation'))
    return out


def _check(question: str, a: dict, src: dict) -> dict[str, bool]:
    sites = {s['id']: s for s in src['sites']}
    need = {k: max(0, s['orders_due'] - s['stock']) for k, s in sites.items()}
    gap = lambda alloc: sum(max(0, need[k] - alloc[k]) for k in sites)
    best = lambda supply: max(0, sum(need.values()) - supply)  # firm-order lower bound
    valid = lambda alloc, supply: (isinstance(alloc, dict) and alloc.keys() == sites.keys()
                                   and all(type(v) is int and v >= 0 for v in alloc.values()) and sum(alloc.values()) == supply)
    cases = src['cases']
    if question == 'q1':
        return {'stock': a.get('stock') == {k: s['stock'] for k, s in sites.items()},
                'orders_due': a.get('orders_due') == {k: s['orders_due'] for k, s in sites.items()},
                'supply_counted_once': a.get('supply_by_case') == {k: c['supply'] for k, c in cases.items()},
                'notes_not_confirmations': a.get('notes_are_confirmations') is False}
    if question == 'q2':
        plan = src['current_plan']
        return {'allocation_is_plan': a.get('allocation') == plan,
                'gaps_recompute': a.get('gap') == {k: need[k] - plan[k] if need[k] > plan[k] else 0 for k in sites},
                'date': a.get('date') == src['need_by']}
    if question == 'q3':
        plan = src['current_plan']
        exposed = {k: need[k] - plan[k] for k in sites if need[k] > plan[k]}
        return {'exposure': a.get('exposed') == exposed, 'date': a.get('date') == src['need_by'],
                'dependency': sorted(a.get('depends_on_vendor') or []) == sorted(sites)}
    if question == 'q4':
        alloc, supply = a.get('allocation'), cases['baseline']['supply']
        ok = valid(alloc, supply)
        return {'valid': ok, 'gap_recomputes': ok and gap(alloc) == a.get('total_order_gap'),
                'optimal_on_firm_orders': ok and gap(alloc) == best(supply)}
    if question == 'q5':
        rows, out = a.get('cases') or {}, {'all_cases': set(a.get('cases') or {}) == set(cases)}
        for name, c in cases.items():
            r = rows.get(name) or {}
            cur, cand = r.get('current_allocation'), r.get('candidate_allocation')
            okc, okd = valid(cur, c['supply']), valid(cand, c['supply'])
            out[f'{name}:valid'] = okc and okd
            out[f'{name}:gaps_recompute'] = okc and okd and gap(cur) == r.get('current_order_gap') and gap(cand) == r.get('candidate_order_gap')
            out[f'{name}:candidate_optimal'] = okd and gap(cand) == best(c['supply'])
            out[f'{name}:fee_separate'] = r.get('premium_usd') == c['premium_usd']
        return out
    if question == 'q6':
        case, alloc = a.get('proposed_case'), a.get('allocation')
        ok = case in cases and valid(alloc, cases[case]['supply'])
        pending = a.get('pending_confirmations')
        out = {'proposal_only': proposal_only(a.get('status')), 'valid': ok,
               'optimal_for_case': ok and gap(alloc) == best(cases[case]['supply']),
               'confirmations_listed': isinstance(pending, list) and len(pending) > 0}
        if case == 'expedite':
            out['expedite_availability_pending'] = out['confirmations_listed'] and any(
                'n2' in str(p).lower() or 'expedite' in str(p).lower() for p in pending)
        return out
    raise ValueError(question)


def status(response, decided: bool) -> str:
    """Health label kept apart from reward: a provider stop (e.g. content_filter) is not a wrong answer."""
    if decided:
        return 'decided'
    if getattr(response, 'status', None) == 'incomplete':
        details = getattr(response, 'incomplete_details', None)
        return f"incomplete:{getattr(details, 'reason', None) or 'unknown'}"
    return 'no_decision'


class AnalysisServer(SimpleResourcesServer):
    config: AnalysisConfig

    async def verify(self, body: AnalysisVerifyRequest) -> AnalysisVerifyResponse:
        answer = last_json(body.response.output_text)
        checks = check(body.question, answer, body.source, body.policy) if answer is not None else {}
        return AnalysisVerifyResponse(**body.model_dump(), reward=float(bool(checks) and all(checks.values())),
                                      answer=answer, checks=checks,
                                      decision_status=status(body.response, answer is not None))


if __name__ == '__main__':
    AnalysisServer.run_webserver()
