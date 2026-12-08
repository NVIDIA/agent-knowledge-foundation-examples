#!/usr/bin/env python3.12
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render one OpenShell sandbox policy per arm combination (contract C-07).

    python3.12 sandbox/make_policy.py --arms retrieval=nemotron,ontology=schema,gpu=cpu,model=frontier \
        --run RUN_DIR --out policy.yaml
    python3.12 sandbox/make_policy.py --list

The base policy (policies/base.yaml) is deep-merged with one delta file per arm
(policies/<arm>-<value>.yaml). A delta has two optional top-level keys:

    merge:   a partial policy; mappings merge recursively, lists append (no duplicates)
    remove:  a list of {path: a.b.c} (delete the mapping key) or {path: a.b.c, item: x}
             (remove one list item, compared after placeholder substitution)

Placeholders in string values: {RUN} (run root inside the sandbox, default /sandbox),
{DOCUMENTS} (documents root, /sandbox-documents), {FRONTIER_CHAT_HOST} (env
FRONTIER_CHAT_HOST: the host of the OpenAI-compatible chat endpoint for the model=frontier
arm; no real endpoint is built in, the example.com placeholder only keeps other arms rendering), {AUTO_ONTOLOGY_HOST} and
{AUTO_ONTOLOGY_PORT} (env AUTO_ONTOLOGY_HOST as host, host:port or https://host[:port];
placeholder host otherwise). A value that is exactly one placeholder takes the variable's
native type, so "{AUTO_ONTOLOGY_PORT}" renders as an integer.

Importable API for the runner (AG-06) and the tests: parse_arms, render, summarize,
policy_sha256, create_args, providers_needed, image_plan, combinations.

Schema reference: OpenShell docs Latest (v0.1.8),
https://docs.nvidia.com/openshell/latest/how-it-works/policies/schema.md
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import yaml

HERE = Path(__file__).resolve().parent
POLICY_DIR = HERE / "policies"

ARMS: dict[str, tuple[str, ...]] = {
    "retrieval": ("none", "bm25", "nemotron"),
    "ontology": ("schema", "auto_ontology"),
    "gpu": ("cpu", "gpu"),
    "model": ("frontier", "nemotron"),
}
ARM_ORDER = tuple(ARMS)

DEFAULT_SANDBOX_ROOT = "/sandbox"
DOCUMENTS_ROOT = "/sandbox-documents"
DOCUMENTS_RELATIVE = "data/documents"
WRITABLE_RUN_DIRS = ("scripts", "outputs", "receipts", "answers")

RELAY_BINARY = "/usr/local/bin/nemo-relay"
PYTHON_BINARY = "/usr/local/bin/python3.12"
NODE_BINARY = "/usr/local/bin/node"

NVIDIA_HOST = "integrate.api.nvidia.com"
RERANK_HOST = "ai.api.nvidia.com"
EMBED_PATH = "/v1/embeddings"
RERANK_PATH = "/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"
CHAT_NEMOTRON_PATH = "/v1/chat/completions"
CHAT_FRONTIER_PATH = "/v1/chat/completions"  # OpenAI-compatible route on the inference hub (D-12)
FRONTIER_CHAT_HOST_DEFAULT = "inference-hub.example.com"  # placeholder: set FRONTIER_CHAT_HOST for model=frontier
FRONTIER_PROVIDER_ID = "inference-hub"  # policies/providers/inference-hub.yaml holds FRONTIER_MODEL_API_KEY
AUTO_ONTOLOGY_HOST_PLACEHOLDER = "auto-ontology.example.internal"

PLACEHOLDER = re.compile(r"\{([A-Z_]+)\}")


class PolicyError(ValueError):
    """Bad arms, bad delta file or unknown placeholder."""


# --------------------------------------------------------------------------- arms


def parse_arms(text: str) -> dict[str, str]:
    """'retrieval=none,ontology=schema,gpu=cpu,model=frontier' -> dict. Strict: every arm
    exactly once, every value known."""
    arms: dict[str, str] = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        if "=" not in part:
            raise PolicyError(f"arm '{part}' is not name=value")
        name, value = (s.strip() for s in part.split("=", 1))
        if name not in ARMS:
            raise PolicyError(f"unknown arm '{name}'; known: {', '.join(ARM_ORDER)}")
        if value not in ARMS[name]:
            raise PolicyError(f"unknown value '{value}' for arm '{name}'; known: {', '.join(ARMS[name])}")
        if name in arms:
            raise PolicyError(f"arm '{name}' given twice")
        arms[name] = value
    missing = [a for a in ARM_ORDER if a not in arms]
    if missing:
        raise PolicyError(f"missing arm(s): {', '.join(missing)}")
    return {a: arms[a] for a in ARM_ORDER}


def combinations() -> list[dict[str, str]]:
    """All 24 arm combinations in a fixed order."""
    return [dict(zip(ARM_ORDER, values)) for values in itertools.product(*(ARMS[a] for a in ARM_ORDER))]


def arms_text(arms: dict[str, str]) -> str:
    return ",".join(f"{a}={arms[a]}" for a in ARM_ORDER)


# --------------------------------------------------------------------------- variables


def _auto_ontology_endpoint() -> tuple[str, int]:
    raw = os.environ.get("AUTO_ONTOLOGY_HOST", "").strip()
    if not raw:
        return AUTO_ONTOLOGY_HOST_PLACEHOLDER, 443
    parts = urlsplit(raw if "://" in raw else f"//{raw}")
    host = parts.hostname or AUTO_ONTOLOGY_HOST_PLACEHOLDER
    port = parts.port or (80 if parts.scheme == "http" else 443)
    return host, int(port)


def variables(run_dir: str | os.PathLike[str] | None, sandbox_root: str = DEFAULT_SANDBOX_ROOT) -> dict[str, object]:
    host, port = _auto_ontology_endpoint()
    return {
        "RUN": sandbox_root.rstrip("/") or "/",
        "RUN_HOST": str(run_dir) if run_dir is not None else "",
        "DOCUMENTS": DOCUMENTS_ROOT,
        "FRONTIER_CHAT_HOST": os.environ.get("FRONTIER_CHAT_HOST", "").strip() or FRONTIER_CHAT_HOST_DEFAULT,
        "AUTO_ONTOLOGY_HOST": host,
        "AUTO_ONTOLOGY_PORT": port,
    }


def substitute(node, variables_: dict[str, object]):
    """Replace {NAME} placeholders in every string of a YAML tree."""
    if isinstance(node, dict):
        return {substitute(k, variables_): substitute(v, variables_) for k, v in node.items()}
    if isinstance(node, list):
        return [substitute(v, variables_) for v in node]
    if isinstance(node, str):
        whole = PLACEHOLDER.fullmatch(node)
        if whole:
            name = whole.group(1)
            if name not in variables_:
                raise PolicyError(f"unknown placeholder {{{name}}}")
            return variables_[name]

        def repl(m: re.Match[str]) -> str:
            name = m.group(1)
            if name not in variables_:
                raise PolicyError(f"unknown placeholder {{{name}}}")
            return str(variables_[name])

        return PLACEHOLDER.sub(repl, node)
    return node


# --------------------------------------------------------------------------- merge


def deep_merge(base, delta):
    """Mappings merge recursively; lists append items not already present; scalars replace."""
    if isinstance(base, dict) and isinstance(delta, dict):
        out = dict(base)
        for key, value in delta.items():
            out[key] = deep_merge(base[key], value) if key in base else copy.deepcopy(value)
        return out
    if isinstance(base, list) and isinstance(delta, list):
        out = list(base)
        for item in delta:
            if item not in out:
                out.append(copy.deepcopy(item))
        return out
    return copy.deepcopy(delta)


def apply_removals(policy: dict, removals: list[dict]) -> dict:
    out = copy.deepcopy(policy)
    for spec in removals or []:
        if not isinstance(spec, dict) or "path" not in spec:
            raise PolicyError(f"bad removal {spec!r}: need {{path: a.b.c[, item: x]}}")
        keys = str(spec["path"]).split(".")
        parent = out
        for key in keys[:-1]:
            if not isinstance(parent, dict) or key not in parent:
                raise PolicyError(f"removal path '{spec['path']}' does not exist")
            parent = parent[key]
        last = keys[-1]
        if not isinstance(parent, dict) or last not in parent:
            raise PolicyError(f"removal path '{spec['path']}' does not exist")
        if "item" in spec:
            target = parent[last]
            if not isinstance(target, list):
                raise PolicyError(f"removal path '{spec['path']}' is not a list")
            if spec["item"] not in target:
                raise PolicyError(f"removal item {spec['item']!r} is not in '{spec['path']}'")
            parent[last] = [x for x in target if x != spec["item"]]
        else:
            del parent[last]
    return out


def _load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return {} if data is None else data


def load_base() -> dict:
    return _load_yaml(POLICY_DIR / "base.yaml")


def load_delta(arm: str, value: str) -> dict:
    path = POLICY_DIR / f"{arm}-{value}.yaml"
    if not path.exists():
        raise PolicyError(f"missing delta file {path.name}")
    delta = _load_yaml(path)
    unknown = set(delta) - {"merge", "remove"}
    if unknown:
        raise PolicyError(f"{path.name}: unknown top-level key(s) {sorted(unknown)}; use merge/remove")
    return delta


def render(arms: dict[str, str], run_dir: str | os.PathLike[str] | None = None,
           sandbox_root: str = DEFAULT_SANDBOX_ROOT) -> dict:
    """Base + deltas (retrieval, ontology, gpu, model order) with placeholders substituted."""
    arms = parse_arms(arms_text(arms)) if isinstance(arms, dict) else parse_arms(arms)
    vars_ = variables(run_dir, sandbox_root)
    policy = substitute(load_base(), vars_)
    for arm in ARM_ORDER:
        delta = substitute(load_delta(arm, arms[arm]), vars_)
        policy = deep_merge(policy, delta.get("merge") or {})
        policy = apply_removals(policy, delta.get("remove") or [])
    return policy


# --------------------------------------------------------------------------- summary


def canonical_yaml(policy: dict) -> str:
    return yaml.safe_dump(policy, sort_keys=True, default_flow_style=False, allow_unicode=True)


def policy_sha256(policy: dict) -> str:
    return hashlib.sha256(canonical_yaml(policy).encode("utf-8")).hexdigest()


def _under(path: str, root: str) -> bool:
    root = root.rstrip("/")
    return path == root or path.startswith(root + "/")


def endpoint_catalog(vars_: dict[str, object]) -> dict[str, str]:
    """Every endpoint any arm can switch on, as host or host/path."""
    return {
        "embed": f"{NVIDIA_HOST}{EMBED_PATH}",
        "rerank": f"{RERANK_HOST}{RERANK_PATH}",
        "chat_nemotron": f"{NVIDIA_HOST}{CHAT_NEMOTRON_PATH}",
        "chat_frontier": f"{vars_['FRONTIER_CHAT_HOST']}{CHAT_FRONTIER_PATH}",
        "auto_ontology": str(vars_["AUTO_ONTOLOGY_HOST"]),
    }


def summarize(policy: dict, sandbox_root: str = DEFAULT_SANDBOX_ROOT) -> dict:
    """Behavior view of a rendered policy, independent of exact key names where possible.

    readonly_mounts / readwrite_mounts: absolute paths under the run root or the documents
    root (system baseline paths and device nodes are not mounts). allowed_network: binary ->
    sorted list of host or host/path. denied_hosts: catalog endpoints no binary may reach.
    gpu: a GPU device grant is present. mounted_documents: the documents root is readable."""
    fs = policy.get("filesystem_policy") or {}
    read_only = [str(p) for p in fs.get("read_only") or []]
    read_write = [str(p) for p in fs.get("read_write") or []]

    def is_mount(p: str) -> bool:
        return _under(p, sandbox_root) or _under(p, DOCUMENTS_ROOT)

    allowed: dict[str, set[str]] = {}
    for rule in (policy.get("network_policies") or {}).values():
        binaries = [b.get("path") if isinstance(b, dict) else str(b) for b in rule.get("binaries") or []]
        for endpoint in rule.get("endpoints") or []:
            host = str(endpoint.get("host", ""))
            # REST allow rules are `- allow: {method, path}` (OpenShell 0.1.9 schema; bare method/path was rejected in SP-03)
            matchers = [r.get("allow", r) for r in endpoint.get("rules") or [] if isinstance(r, dict)]
            targets = [f"{host}{m['path']}" for m in matchers if isinstance(m, dict) and "path" in m] or [host]
            for binary in binaries:
                allowed.setdefault(str(binary), set()).update(targets)

    allowed_all = set().union(*allowed.values()) if allowed else set()

    def reachable(target: str) -> bool:
        """A catalog entry is reachable when some rule allows it exactly, or allows its whole
        host (bare host entry), or the entry itself is a bare host and some path on it is allowed."""
        host = target.split("/")[0]
        for a in allowed_all:
            if a == target or a == host:
                return True
            if "/" not in target and a.split("/")[0] == host:
                return True
        return False

    vars_ = variables(None, sandbox_root)
    denied = sorted(t for t in endpoint_catalog(vars_).values() if not reachable(t))

    return {
        "readonly_mounts": sorted(p for p in read_only if is_mount(p)),
        "readwrite_mounts": sorted(p for p in read_write if is_mount(p)),
        "allowed_network": {b: sorted(t) for b, t in sorted(allowed.items())},
        "denied_hosts": denied,
        "gpu": any(p.startswith("/dev/nvidia") for p in read_write + read_only),
        "mounted_documents": any(_under(p, DOCUMENTS_ROOT) for p in read_only),
    }


# --------------------------------------------------------------------------- runner helpers


def create_args(arms: dict[str, str]) -> list[str]:
    """Extra flags for `openshell sandbox create` implied by the arms (policy is passed with --policy)."""
    arms = parse_arms(arms_text(arms))
    return ["--gpu"] if arms["gpu"] == "gpu" else []


def providers_needed(arms: dict[str, str]) -> list[str]:
    """Provider profile ids the sandbox must have attached (see policies/providers/). One profile per credential:
    OpenShell composes a profile into a `_provider_<name>` rule granting its endpoints to its binaries, and accepts one
    provider per credential env name per sandbox (SP-03, 2026-11-19), so `nvidia` carries NVIDIA_API_KEY for both the
    gateway's chat and the interpreter's embed and rerank, with path rules and the gateway as its only binary; the
    interpreter's access comes from the retrieval delta alone. `inference-hub` carries FRONTIER_MODEL_API_KEY."""
    arms = parse_arms(arms_text(arms))
    ids = {FRONTIER_PROVIDER_ID if arms["model"] == "frontier" else "nvidia"}
    if arms["retrieval"] == "nemotron":
        ids.add("nvidia")
    if arms["ontology"] == "auto_ontology":
        ids.add("auto-ontology")
    return sorted(ids)


RUN_IMAGE_PREFIX = "cyber-triage-run"


def image_plan(arms: dict[str, str], run_dir: str | os.PathLike[str],
               sandbox_root: str = DEFAULT_SANDBOX_ROOT) -> dict[str, object]:
    """How the run enters the sandbox (decision D-15, 2026-11-19): as an image layer built on the host, FROM the
    sandbox image with the staged run copied to the run root and, only when the policy mounts them, the documents
    copied to the documents root. OpenShell uploads run under the sandbox's Landlock policy and filesystem grants cannot
    be removed after start, so a read-only run root (C-07) cannot be filled by `--upload`; a layer is present before
    the sandbox starts and its image id is the run's content hash. Returns the build-context layout and the
    Dockerfile text (the base image arrives as --build-arg BASE)."""
    arms = parse_arms(arms_text(arms))
    run = Path(run_dir)
    context = [{"source": str(run), "context_path": "sandbox", "exclude": DOCUMENTS_RELATIVE, "destination": sandbox_root,
                "note": "RUN without data/documents; the image symlinks data/documents to the documents root"}]
    lines = ["ARG BASE", "FROM ${BASE}", f"COPY --chown=1000:1000 sandbox/ {sandbox_root}/"]
    if arms["retrieval"] != "none":
        context.append({"source": str(run / DOCUMENTS_RELATIVE), "context_path": "sandbox-documents", "exclude": "",
                        "destination": DOCUMENTS_ROOT, "note": "documents root, read-only under this arm"})
        lines.append(f"COPY --chown=1000:1000 sandbox-documents/ {DOCUMENTS_ROOT}/")
    return {"context": context, "dockerfile": "\n".join(lines) + "\n", "tag_prefix": RUN_IMAGE_PREFIX}


# --------------------------------------------------------------------------- cli


def header(arms: dict[str, str], run_dir: str | None, sha: str) -> str:
    lines = [
        "# Rendered by evals/cyber-exposure-triage/sandbox/make_policy.py (contract C-07).",
        f"# arms: {arms_text(arms)}",
        f"# run: {run_dir or '-'}",
        f"# policy_sha256: {sha}",
        "# schema: OpenShell Latest (v0.1.8) https://docs.nvidia.com/openshell/latest/how-it-works/policies/schema.md",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arms", help="retrieval=..,ontology=..,gpu=..,model=..")
    ap.add_argument("--run", help="host run directory (recorded in the header; drives image_plan)")
    ap.add_argument("--out", help="output policy YAML path (default: stdout)")
    ap.add_argument("--sandbox-root", default=DEFAULT_SANDBOX_ROOT, help="run root inside the sandbox")
    ap.add_argument("--list", action="store_true", help="print all 24 arm combinations and exit")
    ap.add_argument("--summary", action="store_true", help="also print the behavior summary as YAML")
    args = ap.parse_args(argv)

    if args.list:
        for combo in combinations():
            print(arms_text(combo))
        return 0
    if not args.arms:
        ap.error("--arms is required unless --list is given")
    try:
        arms = parse_arms(args.arms)
        policy = render(arms, args.run, args.sandbox_root)
    except PolicyError as exc:
        print(f"make_policy: {exc}", file=sys.stderr)
        return 2
    sha = policy_sha256(policy)
    text = header(arms, args.run, sha) + canonical_yaml(policy)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"policy_sha256={sha} out={args.out}")
    else:
        sys.stdout.write(text)
        print(f"# policy_sha256={sha}")
    if args.summary:
        sys.stdout.write(yaml.safe_dump(summarize(policy, args.sandbox_root), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
