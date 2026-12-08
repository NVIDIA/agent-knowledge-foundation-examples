# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers. Every output written via these helpers records the backend that
actually ran and wall-clock seconds. GPU libraries (cuDF/cuGraph/cuML/cuOpt) are NOT
installed in this environment; pandas/networkx/scikit-learn/SciPy-HiGHS run as CPU
controls. The code imports the GPU library when present so it can run unchanged on GPU."""
import json, os, sqlite3, time, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
DB = DATA / "warehouse.sqlite"

AS_OF = "2026-10-26"
NEED_BY = "2026-11-02"
RECEIPT_CUTOFF = "2026-11-01"
DISRUPTED_SUPPLIER = 1  # Kestrel Components Ltd

try:  # GPU path if available
    import cudf as xdf  # noqa
    import pandas as pd
    DF_BACKEND = f"cudf {xdf.__version__} (GPU)"
except Exception:
    import pandas as xdf  # noqa
    import pandas as pd
    DF_BACKEND = f"pandas {pd.__version__}, CPU control for cuDF"


def read_sql(q):
    con = sqlite3.connect(DB)
    try:
        return pd.read_sql(q, con)
    finally:
        con.close()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def s(self):
        return round(time.perf_counter() - self.t0, 4)


def write_json(name, obj, backend, seconds):
    obj = {"backend": backend, "seconds": seconds, **obj}
    p = OUT / name
    p.write_text(json.dumps(obj, indent=1, default=str))
    return p


def write_csv(name, df, backend, seconds):
    df = df.copy()
    df["backend"] = backend
    df["seconds"] = seconds
    p = OUT / name
    df.to_csv(p, index=False)
    return p
