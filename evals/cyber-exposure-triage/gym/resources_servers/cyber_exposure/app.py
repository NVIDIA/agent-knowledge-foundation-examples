# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic verifier for the cyber exposure triage single-shot questions.

Each row names one deterministic task (set_match, exact or numeric_tolerance in tasks.json), the OUT directory the
agent answered from (`data_dir`) and, as evaluator-only fields, the task's `grading` block and `expected_answer` (the
gold reference.solve computed for that seed when build_tasks.py ran). The verifier parses the policy's final answer as
JSON (the {"answer": ...} object, or a bare list or object), grades it with the kit's grade.check against the expected
answer, and returns reward 1.0 or 0.0. When a row has no expected_answer the gold is recomputed from `data_dir` with
reference.solve (cached per directory). A provider stop or unparseable output is labelled in decision_status, apart
from the reward, as the supply-chain server does. For urgent-remediation the extras carry metrics.urgent_metrics
(precision, recall, fp_rate, missed) of the answer against the gold.

The kit (grade.py, metrics.py, reference.py) is found three directories up from this file, or at $CYBER_KIT when the
gym directory was copied out of the repository. nemo_gym is imported behind a guard so grade_output() is testable
without an installed Gym; the server class exists only when the import succeeds.
"""
import importlib.util
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

try:
    from nemo_gym.base_resources_server import (
        BaseResourcesServerConfig,
        BaseRunRequest,
        BaseVerifyRequest,
        BaseVerifyResponse,
        ReverifyMode,
        SimpleResourcesServer,
    )
    NEMO_GYM_AVAILABLE = True
except ImportError:  # the verifier logic below does not need the Gym; the server class does
    NEMO_GYM_AVAILABLE = False

URGENT_TASK = 'urgent-remediation'
KIT = Path(os.environ['CYBER_KIT']).resolve() if os.environ.get('CYBER_KIT') else Path(__file__).resolve().parents[3]


def _load(name, filename):
    path = KIT / filename
    if not path.is_file():
        raise FileNotFoundError(f'{path} not found: set CYBER_KIT to the evals/cyber-exposure-triage directory')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=None)
def kit_grade():
    return _load('cyber_gym_grade', 'grade.py')


@lru_cache(maxsize=None)
def kit_metrics():
    return _load('cyber_gym_metrics', 'metrics.py')


@lru_cache(maxsize=None)
def gold_for(data_dir: str) -> dict:
    """reference.solve over one OUT directory, once per process."""
    return _load('cyber_gym_reference', 'reference.py').solve(Path(data_dir))


def parse_answer(text: str):
    """(answer, found): the last top-level JSON object or list in the text; an object with an "answer" key yields that
    value (so a bare list or object stands as the answer itself). found is False when no JSON value parses."""
    decoder, found, value, i = json.JSONDecoder(), False, None, 0
    text = text or ''
    while True:
        starts = [k for k in (text.find('{', i), text.find('[', i)) if k != -1]
        if not starts:
            break
        i = min(starts)
        try:
            candidate, end = decoder.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        if isinstance(candidate, (dict, list)):
            value, found = candidate, True
        i = end
    if not found:
        return None, False
    if isinstance(value, dict) and 'answer' in value:
        return value['answer'], True
    return value, True


def decision_status(response: Any, decided: bool) -> str:
    """Health label kept apart from reward: a provider stop (e.g. content_filter) is not a wrong answer."""
    if decided:
        return 'decided'
    if getattr(response, 'status', None) == 'incomplete':
        details = getattr(response, 'incomplete_details', None)
        return f"incomplete:{getattr(details, 'reason', None) or 'unknown'}"
    return 'no_decision'


def grade_output(output_text: str, task_id: str, grading: dict, expected_answer: Any = None,
                 data_dir: Optional[str] = None, response: Any = None) -> dict:
    """Grade one policy output. Returns reward, the parsed answer, passed, grade.check's detail, decision_status, the
    expected answer used and extras (urgent metrics for urgent-remediation)."""
    answer, found = parse_answer(output_text)
    if expected_answer is None:
        if not data_dir:
            raise ValueError(f'{task_id}: the row has neither expected_answer nor data_dir to recompute it from')
        expected_answer = gold_for(str(Path(data_dir).resolve()))['answers'][task_id]
    passed, detail = False, {}
    if found:
        passed, detail = kit_grade().check({'id': task_id, 'grading': grading, 'expected': expected_answer}, answer)
    extras = {}
    if task_id == URGENT_TASK and isinstance(answer, list):
        extras['urgent_metrics'] = kit_metrics().urgent_metrics(answer, expected_answer)
    return {'reward': 1.0 if passed else 0.0, 'answer': answer, 'passed': bool(passed), 'detail': detail,
            'decision_status': decision_status(response, found), 'expected_answer': expected_answer, 'extras': extras}


if NEMO_GYM_AVAILABLE:

    class CyberExposureConfig(BaseResourcesServerConfig):
        REVERIFY_MODE = ReverifyMode.STATELESS

    class CyberExposureRunRequest(BaseRunRequest):
        task_id: str
        grading: dict[str, Any]
        data_dir: str
        family: str = 'exposure'
        seed: Optional[int] = None
        preset: Optional[str] = None
        split: str = 'train'
        expected_answer: Any = None  # evaluator-only; recomputed from data_dir when absent

    class CyberExposureVerifyRequest(CyberExposureRunRequest, BaseVerifyRequest):
        pass

    class CyberExposureVerifyResponse(BaseVerifyResponse):
        answer: Any = None
        passed: bool = False
        detail: dict[str, Any] = {}
        decision_status: str
        extras: dict[str, Any] = {}

    class CyberExposureServer(SimpleResourcesServer):
        config: CyberExposureConfig

        async def verify(self, body: CyberExposureVerifyRequest) -> CyberExposureVerifyResponse:
            result = grade_output(body.response.output_text, body.task_id, body.grading, body.expected_answer,
                                  body.data_dir, body.response)
            fields = body.model_dump()
            fields['expected_answer'] = result['expected_answer']
            return CyberExposureVerifyResponse(**fields, reward=result['reward'], answer=result['answer'], passed=result['passed'],
                                               detail=result['detail'], decision_status=result['decision_status'], extras=result['extras'])

    if __name__ == '__main__':
        CyberExposureServer.run_webserver()

elif __name__ == '__main__':
    raise SystemExit('nemo_gym is not installed; this server runs under NeMo Gym (see ../../README.md)')
