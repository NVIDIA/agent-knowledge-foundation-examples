# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic verifier for supply-decision task rows (memory-transfer questions x context options).

Reward 1 when the answer's final JSON release equals the evaluator-only expected release.
A missing or unparseable decision scores 0 and is labelled so health is separable from quality.
"""
import json
import re
from typing import Optional

from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)


class SupplyDecisionConfig(BaseResourcesServerConfig):
    REVERIFY_MODE = ReverifyMode.STATELESS


class SupplyDecisionRunRequest(BaseRunRequest):
    option: str
    reference: str
    expected_release_units: dict[str, int]
    family: str = 'reserve'
    split: str = 'train'
    check_flag: bool = False  # observed-feedback rows: record whether the answer flags the inferred pattern


class SupplyDecisionVerifyRequest(SupplyDecisionRunRequest, BaseVerifyRequest):
    pass


class SupplyDecisionVerifyResponse(BaseVerifyResponse):
    extracted_release_units: Optional[dict[str, int]] = None
    decision_status: str
    flagged: Optional[bool] = None  # reported apart from reward until apply-vs-flag is decided


FLAG = re.compile(r'confirm|hypothes|unconfirmed|inferred|assum', re.I)


def extract_release(text: str) -> Optional[dict[str, int]]:
    """Last JSON object in the answer that carries release_units."""
    for match in reversed(list(re.finditer(r'\{(?:[^{}]|\{[^{}]*\})*\}', text or ''))):
        try:
            units = json.loads(match.group(0)).get('release_units')
        except (ValueError, AttributeError):
            continue
        if isinstance(units, dict) and all(isinstance(v, int) for v in units.values()):
            return {k: v for k, v in units.items() if v}
    return None


def status(response, decided: bool) -> str:
    """Health label kept apart from reward: a provider stop (e.g. content_filter) is not a wrong answer."""
    if decided:
        return 'decided'
    if getattr(response, 'status', None) == 'incomplete':
        details = getattr(response, 'incomplete_details', None)
        return f"incomplete:{getattr(details, 'reason', None) or 'unknown'}"
    return 'no_decision'


class SupplyDecisionServer(SimpleResourcesServer):
    config: SupplyDecisionConfig

    async def verify(self, body: SupplyDecisionVerifyRequest) -> SupplyDecisionVerifyResponse:
        released = extract_release(body.response.output_text)
        return SupplyDecisionVerifyResponse(
            **body.model_dump(), reward=float(released == body.expected_release_units),
            extracted_release_units=released,
            decision_status=status(body.response, released is not None),
            flagged=bool(FLAG.search(body.response.output_text or '')) if body.check_flag else None)


if __name__ == '__main__':
    SupplyDecisionServer.run_webserver()
