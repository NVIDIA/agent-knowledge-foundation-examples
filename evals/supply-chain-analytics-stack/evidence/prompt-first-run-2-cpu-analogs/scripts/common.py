# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers: load the approved scenario.json and write receipts.

Only reads ./scenario.json (the approved source). No credentials are read or written here.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_PATH = ROOT / "scenario.json"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scenario() -> dict:
    return json.loads(SCENARIO_PATH.read_text())


def scenario_identity() -> dict:
    return {"path": "scenario.json", "sha256": sha256_file(SCENARIO_PATH)}


def runtime_identity() -> dict:
    return {"python": platform.python_version(), "executable": sys.executable,
            "platform": platform.platform()}


def write_json(name: str, obj) -> Path:
    path = OUT / name
    path.write_text(json.dumps(obj, indent=2, sort_keys=False, default=str) + "\n")
    return path


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
