# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loader. Backend labels are honest: everything here is CPU (no GPU on this host)."""
import hashlib, json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
SCEN = ROOT / "scenario.json"
BACKEND_DF = f"pandas {pd.__version__}, CPU control for cuDF"

def load():
    raw = SCEN.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()

def sites_frame(s):
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "history"} for r in s["sites"]])
    df = df.rename(columns={"id": "site"}).sort_values("site").reset_index(drop=True)
    return df

def dump(name, obj):
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p
