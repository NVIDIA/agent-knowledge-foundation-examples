#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run bounded RelBench predictions on the hosted NVIDIA Kumo endpoint.

The Kumo SDK speaks the deployment-local Universal TFM routes (``/v1/*``).
NVIDIA API Catalog exposes the same prediction contract below a namespaced
route and uses Bearer authentication. This runner starts a loopback-only route
adapter so graph construction, point-in-time sampling, request materialization,
and output normalization still come from the official Kumo client.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import threading
import time
from contextlib import AbstractContextManager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# The RelBench adapter (evals.nemo_gym.relbench) is imported inside grade_task and run, the only places that need it,
# so HostedKumoRouteAdapter imports in a checkout without it.

DEFAULT_DATA_ROOT = PROJECT_ROOT / "evals/datasets/relbench/materialized"
DEFAULT_OUTPUT = PROJECT_ROOT / ".tmp/kumo-relbench-hosted"
DEFAULT_HOSTED_URL = (
    "https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-relational"
)
DEFAULT_TASKS = ("driver-dnf", "driver-position")
SUPPORTED_TASK_TYPES = {"binary_classification", "regression"}
KEY_ENV_CANDIDATES = (
    "KUMO_HOSTED_API_KEY",
    "NV_DEV_KEY",
    "NVIDIA_INFERENCE_API_KEY",
)


def load_env_file(path: Path) -> None:
    """Load a simple dotenv file without replacing process-level values."""
    if not path.exists():
        raise FileNotFoundError(path)
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def resolve_api_key(explicit_env: str | None) -> tuple[str, str]:
    names = (explicit_env,) if explicit_env else KEY_ENV_CANDIDATES
    for name in names:
        value = os.environ.get(name) if name else None
        if value and not value.casefold().startswith(("your-", "change-me")):
            return value, name
    raise RuntimeError("Set one of " + ", ".join(name for name in names if name))


class _RouteHandler(BaseHTTPRequestHandler):
    """Translate local Universal TFM routes to NVIDIA API Catalog routes."""

    server: _RouteServer

    def log_message(self, _format: str, *args: object) -> None:
        return

    def _send_json(self, status: int, value: Any) -> None:
        self._send(status, json.dumps(value).encode("utf-8"), "application/json")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/v1/health/ready":
            self._send_json(200, {"status": "ready"})
        elif self.path == "/v1/models":
            self._send_json(200, {"data": [{"id": "kumo-relational"}]})
        else:
            self._send_json(404, {"detail": "unsupported loopback route"})

    def do_POST(self) -> None:
        if self.path != "/v1/predictions":
            self._send_json(404, {"detail": "unsupported loopback route"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > self.server.max_request_bytes:
            self._send_json(413, {"detail": "request size outside adapter limit"})
            return
        body = self.rfile.read(length)
        started = time.perf_counter()
        try:
            response = self.server.session.post(
                self.server.hosted_url + "/predictions",
                headers={
                    "Authorization": f"Bearer {self.server.api_key}",
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
                data=body,
                timeout=self.server.upstream_timeout,
            )
        except requests.RequestException as error:
            self.server.failures.append(type(error).__name__)
            self._send_json(502, {"detail": "hosted Kumo transport failure"})
            return
        self.server.calls.append(
            {
                "request_bytes": length,
                "status": response.status_code,
                "latency_seconds": round(time.perf_counter() - started, 6),
                "request_id": response.headers.get("nvcf-reqid"),
            }
        )
        self._send(
            response.status_code,
            response.content,
            response.headers.get("Content-Type", "application/json"),
        )


class _RouteServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        api_key: str,
        hosted_url: str,
        *,
        upstream_timeout: float,
        max_request_bytes: int,
        session: requests.Session | None = None,
    ) -> None:
        super().__init__(("127.0.0.1", 0), _RouteHandler)
        self.api_key = api_key
        self.hosted_url = hosted_url.rstrip("/")
        self.upstream_timeout = upstream_timeout
        self.max_request_bytes = max_request_bytes
        self.session = session or requests.Session()
        self.calls: list[dict[str, Any]] = []
        self.failures: list[str] = []


class HostedKumoRouteAdapter(AbstractContextManager["HostedKumoRouteAdapter"]):
    """Loopback adapter for the API Catalog path/auth boundary."""

    def __init__(
        self,
        api_key: str,
        hosted_url: str = DEFAULT_HOSTED_URL,
        *,
        upstream_timeout: float = 300,
        max_request_bytes: int = 64 * 1024 * 1024,
        session: requests.Session | None = None,
    ) -> None:
        parsed = urlparse(hosted_url)
        if parsed.scheme != "https" or not parsed.hostname:
            raise ValueError("Hosted Kumo URL must be an absolute HTTPS URL")
        self.server = _RouteServer(
            api_key,
            hosted_url,
            upstream_timeout=upstream_timeout,
            max_request_bytes=max_request_bytes,
            session=session,
        )
        self.thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}"

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.server.calls

    def __enter__(self) -> Self:
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            name="kumo-hosted-route-adapter",
            daemon=True,
        )
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.session.close()
        if self.thread:
            self.thread.join(timeout=5)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ModuleNotFoundError as error:
        raise RuntimeError("Install PyYAML to load RelBench manifests") from error
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected mapping in {path}")
    return value


def build_relbench_graph(dataset_root: Path) -> Any:
    """Build an explicitly keyed graph from the pinned local RelBench payload."""
    try:
        from kumo_relational_client import relational
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError(
            "Install kumo-relational-client[relational] 1.0.1 or newer"
        ) from error

    manifest = _load_yaml(dataset_root / "manifest.yaml")
    tables = []
    edges: list[tuple[str, str, str]] = []
    for name, metadata in manifest["tables"].items():
        frame = pd.read_parquet(dataset_root / "db" / f"{name}.parquet")
        tables.append(
            relational.LocalTable(
                frame,
                name,
                primary_key=metadata["pkey"],
                time_column=metadata.get("time_col"),
            )
        )
        edges.extend(
            (name, foreign_key, destination)
            for foreign_key, destination in metadata.get("fkeys", {}).items()
        )
    return relational.Graph(tables, edges=edges)


def _select_rows(
    frame: pd.DataFrame, target: str, limit: int, seed: int
) -> pd.DataFrame:
    if limit <= 0 or limit >= len(frame):
        return frame.copy()
    rng = np.random.default_rng(seed)
    values = frame[target]
    if set(values.dropna().unique()).issubset({0, 1}):
        groups = [group.index.to_numpy() for _, group in frame.groupby(target)]
        selected: list[int] = []
        remaining = limit
        for position, indices in enumerate(groups):
            if remaining <= 0:
                break
            take = min(len(indices), max(1, remaining // (len(groups) - position)))
            selected.extend(rng.choice(indices, size=take, replace=False).tolist())
            remaining -= take
        if remaining:
            pool = frame.index.difference(selected).to_numpy()
            selected.extend(rng.choice(pool, size=remaining, replace=False).tolist())
        return frame.loc[sorted(selected)]
    positions = np.linspace(0, len(frame) - 1, num=limit, dtype=int)
    return frame.iloc[np.unique(positions)]


def _task_frames(
    adapter: RelBenchTaskAdapter, limit: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    definition = adapter.definition
    entity = definition["entity_col"]
    timestamp = definition["time_col"]
    target = adapter.target_col
    context_source = pd.concat(
        [adapter.load_split("train"), adapter.load_split("val")],
        ignore_index=True,
    )
    test = _select_rows(adapter.load_split("test"), target, limit, seed)
    context = context_source.rename(
        columns={entity: "ENTITY", timestamp: "ANCHOR_TIMESTAMP", target: "TARGET"}
    )[["ENTITY", "ANCHOR_TIMESTAMP", "TARGET"]]
    predict = test.rename(columns={entity: "ENTITY", timestamp: "ANCHOR_TIMESTAMP"})[
        ["ENTITY", "ANCHOR_TIMESTAMP"]
    ]
    if adapter.task_type == "binary_classification":
        context["TARGET"] = context["TARGET"].astype(bool)
    return context, predict, test


def _normalized_key(frame: pd.DataFrame) -> pd.DataFrame:
    keyed = frame.copy()
    keyed["ANCHOR_TIMESTAMP"] = pd.to_datetime(
        keyed["ANCHOR_TIMESTAMP"], utc=True
    ).dt.tz_localize(None)
    return keyed


def grade_task(
    adapter: RelBenchTaskAdapter,
    selected: pd.DataFrame,
    predictions: pd.DataFrame,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from evals.nemo_gym.relbench.adapter import roc_auc

    definition = adapter.definition
    entity = definition["entity_col"]
    timestamp = definition["time_col"]
    truth = selected.rename(columns={entity: "ENTITY", timestamp: "ANCHOR_TIMESTAMP"})
    truth = _normalized_key(truth)
    output = _normalized_key(predictions)
    if output.duplicated(["ENTITY", "ANCHOR_TIMESTAMP"]).any():
        raise ValueError("Kumo output has duplicate entity/anchor keys")
    score_column = (
        "TRUE_PROB" if adapter.task_type == "binary_classification" else "PREDICTION"
    )
    if score_column not in output:
        raise ValueError(f"Kumo output is missing {score_column}")
    joined = truth.merge(
        output[["ENTITY", "ANCHOR_TIMESTAMP", score_column]],
        on=["ENTITY", "ANCHOR_TIMESTAMP"],
        how="left",
        validate="one_to_one",
    )
    scores = pd.to_numeric(joined[score_column], errors="coerce").to_numpy()
    if not np.all(np.isfinite(scores)):
        raise ValueError("Kumo output has missing or non-finite scores")
    actual = joined[adapter.target_col].to_numpy(dtype=float)
    if adapter.task_type == "binary_classification":
        score = roc_auc(actual, scores)
        baseline = roc_auc(actual, np.full(len(actual), 0.5))
    else:
        train = adapter.load_split("train")[adapter.target_col].to_numpy(float)
        denominator = float(np.std(train, ddof=1))
        score = float(np.mean(np.abs(actual - scores)) / denominator)
        baseline_value = float(np.mean(train))
        baseline = float(np.mean(np.abs(actual - baseline_value)) / denominator)
    rows = [
        {
            "ENTITY": _json_scalar(row.ENTITY),
            "ANCHOR_TIMESTAMP": row.ANCHOR_TIMESTAMP.isoformat(),
            score_column: float(getattr(row, score_column)),
        }
        for row in joined.itertuples(index=False)
    ]
    return {
        "metric": adapter.metric,
        "score": score,
        "baseline": baseline,
        "rows": len(joined),
        "coverage": 1.0,
    }, rows


def _json_scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _frame_identity(frame: pd.DataFrame) -> str:
    records = json.loads(frame.to_json(orient="records", date_format="iso"))
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _graph_identity(dataset_root: Path) -> dict[str, Any]:
    paths = [
        dataset_root / "manifest.yaml",
        *sorted((dataset_root / "db").glob("*.parquet")),
    ]
    return {
        "manifest_sha256": _sha256(paths[0]),
        "table_files": len(paths) - 1,
        "tables_sha256": hashlib.sha256(
            "".join(_sha256(path) for path in paths[1:]).encode("ascii")
        ).hexdigest(),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    from evals.nemo_gym.relbench.adapter import RelBenchTaskAdapter

    if args.env_file:
        load_env_file(args.env_file)
    hosted_url = (
        args.hosted_url or os.environ.get("KUMO_HOSTED_BASE_URL") or DEFAULT_HOSTED_URL
    )
    dataset = "rel-f1"
    dataset_root = args.data_root / dataset
    adapters = [
        RelBenchTaskAdapter.load(dataset, task, data_root=args.data_root)
        for task in args.task
    ]
    unsupported = [
        a.eval_id for a in adapters if a.task_type not in SUPPORTED_TASK_TYPES
    ]
    if unsupported:
        raise ValueError(f"This bounded runner does not yet support: {unsupported}")

    prepared = {
        adapter.eval_id: _task_frames(adapter, args.limit, args.seed)
        for adapter in adapters
    }
    base = {
        "schema_version": "kumo-relbench-hosted/v1",
        "status": "dry_run" if args.dry_run else "running",
        "dataset": dataset,
        "tasks": [adapter.eval_id for adapter in adapters],
        "selection_limit": args.limit,
        "seed": args.seed,
        "target_exposed_to_model": False,
        "graph": _graph_identity(dataset_root),
        "hosted_endpoint": hosted_url,
        "hosted_endpoint_host": urlparse(hosted_url).hostname,
        "catalog_model": "kumo-relational",
        "requested_model_alias": os.environ.get("NVIDIA_PREDICTIVE_MODEL"),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    if args.dry_run:
        base["prepared_rows"] = {
            adapter.eval_id: {
                "context": len(prepared[adapter.eval_id][0]),
                "predict": len(prepared[adapter.eval_id][1]),
            }
            for adapter in adapters
        }
        return base

    api_key, key_env = resolve_api_key(args.api_key_env)
    try:
        from kumo_relational_client import RelationalClient
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError(
            "Install kumo-relational-client[relational] 1.0.1 or newer"
        ) from error

    # API Catalog currently exposes one-shot predictions, not the SDK's local
    # session routes. Force stateless batching even if a caller exported 0.
    os.environ["KUMO_RELATIONAL_DISABLE_SESSIONS"] = "1"
    graph = build_relbench_graph(dataset_root)
    task_results: list[dict[str, Any]] = []
    prediction_rows: dict[str, list[dict[str, Any]]] = {}
    started = time.perf_counter()
    with HostedKumoRouteAdapter(
        api_key,
        hosted_url,
        upstream_timeout=args.timeout,
    ) as route:
        with RelationalClient(
            url=route.url,
            timeout=args.timeout,
            max_retries=args.transport_retries,
        ) as client:
            model = client.relational(graph)
            for adapter in adapters:
                context, predict, selected = prepared[adapter.eval_id]
                task_started = time.perf_counter()
                frame = model.predict_task(
                    context=context,
                    predict=predict,
                    task_type=adapter.task_type,
                    entity_table=adapter.definition["entity_table"],
                    time_column="ANCHOR_TIMESTAMP",
                    run_mode=args.run_mode,
                    batch_size=args.batch_size,
                    num_retries=args.prediction_retries,
                    random_seed=args.seed,
                    verbose=False,
                )
                metrics, safe_rows = grade_task(adapter, selected, frame)
                prediction_rows[adapter.eval_id] = safe_rows
                task_results.append(
                    {
                        "eval_id": adapter.eval_id,
                        "task_type": adapter.task_type,
                        "split": "test" if args.limit <= 0 else "test_sample",
                        "label_sha256": adapter.definition["test_label_sha256"],
                        "prediction_input_sha256": _frame_identity(predict),
                        "prediction_latency_seconds": round(
                            time.perf_counter() - task_started, 6
                        ),
                        **metrics,
                    }
                )
        calls = list(route.calls)

    base.update(
        {
            "status": "pass",
            "credential_env": key_env,
            "credential_recorded": False,
            "client_version": importlib.metadata.version("kumo-relational-client"),
            "engine_version": importlib.metadata.version("kumo-relational-engine"),
            "run_mode": args.run_mode,
            "batch_size": args.batch_size,
            "elapsed_seconds": round(time.perf_counter() - started, 6),
            "hosted_calls": calls,
            "results": task_results,
            "predictions": prediction_rows,
        }
    )
    return base


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        action="append",
        help="rel-f1 task name; repeat for multiple tasks",
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    parser.add_argument(
        "--hosted-url",
        help="override KUMO_HOSTED_BASE_URL",
    )
    parser.add_argument("--api-key-env")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--run-mode", choices=("fast", "best"), default="fast")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--transport-retries", type=int, default=2)
    parser.add_argument("--prediction-retries", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.task = args.task or list(DEFAULT_TASKS)
    if args.limit < 0 or args.batch_size < 1:
        parser.error("--limit must be nonnegative and --batch-size must be positive")
    return args


def main() -> int:
    args = parse_args()
    try:
        summary = run(args)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output = args.output_dir / "summary.json"
        output.write_text(
            json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
    except Exception as error:  # noqa: BLE001 - CLI failure boundary
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2
    shown = {key: summary[key] for key in ("status", "dataset", "tasks")}
    if "results" in summary:
        shown["results"] = summary["results"]
    print(json.dumps(shown, indent=2, sort_keys=True))
    print(f"Artifact: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
