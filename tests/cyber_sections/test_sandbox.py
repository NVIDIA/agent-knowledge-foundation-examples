# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sandbox policies per arm (U-AG-2): every rendered policy allows and denies exactly C-07."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SANDBOX = ROOT / "evals/cyber-exposure-triage/sandbox"
MAKE_POLICY = SANDBOX / "make_policy.py"

pytestmark = pytest.mark.skipif(not MAKE_POLICY.exists(), reason="cyber-exposure-triage sandbox not in this checkout")


def _load():
    spec = importlib.util.spec_from_file_location("cyber_make_policy", MAKE_POLICY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mp = _load() if MAKE_POLICY.exists() else None

EMBED = "integrate.api.nvidia.com/v1/embeddings"
RERANK = "ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"
CHAT = {"frontier": "inference-hub.example.com", "nemotron": "integrate.api.nvidia.com"}
CHAT_PATH = "/v1/chat/completions"  # both model arms are OpenAI-compatible (D-12)
PYTHON = "/usr/local/bin/python3.12"
RELAY = "/usr/local/bin/nemo-relay"


def _roundtrip(arms, run_dir, monkeypatch=None):
    policy = mp.render(arms, run_dir)
    return yaml.safe_load(yaml.safe_dump(policy, sort_keys=True))


def _hosts(targets):
    return {t.split("/")[0] for t in targets}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("AUTO_ONTOLOGY_HOST", raising=False)
    monkeypatch.delenv("FRONTIER_CHAT_HOST", raising=False)


def test_twenty_four_combinations_and_list():
    combos = mp.combinations()
    assert len(combos) == 24 and len({mp.arms_text(c) for c in combos}) == 24
    out = subprocess.run([sys.executable, str(MAKE_POLICY), "--list"], capture_output=True, text=True, check=True)
    assert out.stdout.split() == [mp.arms_text(c) for c in combos]


@pytest.mark.parametrize("arms", mp.combinations() if mp else [], ids=lambda a: mp.arms_text(a))
def test_each_arm_policy_matches_c07(arms, tmp_path):
    run_dir = tmp_path / "runs" / "r1"
    policy = _roundtrip(arms, run_dir)
    s = mp.summarize(policy)

    assert policy["version"] == 1
    mounts = s["readonly_mounts"] + s["readwrite_mounts"]
    assert mounts, "a run root must be mounted"
    assert not any("truth" in m or "evals" in m for m in mounts)
    assert sorted(Path(m).name for m in s["readwrite_mounts"]) == ["answers", "outputs", "receipts", "scripts"]
    assert all(m.startswith(mp.DEFAULT_SANDBOX_ROOT + "/") for m in s["readwrite_mounts"])
    assert mp.DEFAULT_SANDBOX_ROOT in s["readonly_mounts"]

    assert s["mounted_documents"] is (arms["retrieval"] != "none")

    py = set(s["allowed_network"].get(PYTHON, []))
    if arms["retrieval"] == "nemotron":
        assert {EMBED, RERANK} <= py
    else:
        assert not ({EMBED, RERANK} & py)
        assert EMBED in s["denied_hosts"] and RERANK in s["denied_hosts"]

    auto_host = mp.AUTO_ONTOLOGY_HOST_PLACEHOLDER
    if arms["ontology"] == "auto_ontology":
        assert auto_host in py
    else:
        assert auto_host not in _hosts(py) and auto_host in s["denied_hosts"]

    relay = s["allowed_network"].get(RELAY, [])
    assert _hosts(relay) == {CHAT[arms["model"]]}
    # the model endpoint is for the Relay gateway binary only: python and node never see a chat path
    for binary, targets in s["allowed_network"].items():
        if binary != RELAY:
            assert not any(t.endswith("/v1/messages") or t.endswith("/v1/chat/completions") for t in targets)
    other = CHAT["nemotron" if arms["model"] == "frontier" else "frontier"]
    assert other + CHAT_PATH in s["denied_hosts"]
    assert mp.providers_needed(arms) == sorted({"inference-hub" if arms["model"] == "frontier" else "nvidia"}
                                               | ({"nvidia"} if arms["retrieval"] == "nemotron" else set())
                                               | ({"auto-ontology"} if arms["ontology"] == "auto_ontology" else set()))

    assert s["gpu"] is (arms["gpu"] == "gpu")
    assert mp.create_args(arms) == (["--gpu"] if arms["gpu"] == "gpu" else [])
    assert policy["landlock"]["compatibility"] == "hard_requirement"
    assert policy["process"]["run_as_user"] != "0"

    plan = mp.image_plan(arms, run_dir)
    assert plan["context"][0]["destination"] == mp.DEFAULT_SANDBOX_ROOT and plan["context"][0]["exclude"] == "data/documents"
    assert (len(plan["context"]) == 2) is (arms["retrieval"] != "none")
    assert plan["dockerfile"].startswith("ARG BASE\nFROM ${BASE}\nCOPY --chown=1000:1000 sandbox/ /sandbox/\n")
    assert ("sandbox-documents/ /sandbox-documents/" in plan["dockerfile"]) is (arms["retrieval"] != "none")


def test_every_combination_has_a_distinct_sha(tmp_path):
    shas = {mp.arms_text(c): mp.policy_sha256(mp.render(c, tmp_path)) for c in mp.combinations()}
    assert len(set(shas.values())) == 24
    # the sha is stable across run directories and across yaml round trips
    c = mp.combinations()[0]
    assert mp.policy_sha256(mp.render(c, tmp_path / "other")) == shas[mp.arms_text(c)]
    assert mp.policy_sha256(_roundtrip(c, tmp_path)) == shas[mp.arms_text(c)]


def test_parse_arms_is_strict():
    assert mp.parse_arms("model=frontier,gpu=cpu,ontology=schema,retrieval=none") == {
        "retrieval": "none", "ontology": "schema", "gpu": "cpu", "model": "frontier"}
    for bad in ("retrieval=bm25,ontology=schema,gpu=cpu,model=frontier,color=red",
                "retrieval=hybrid,ontology=schema,gpu=cpu,model=frontier",
                "retrieval=bm25,ontology=schema,gpu=cpu",
                "retrieval=bm25,retrieval=none,ontology=schema,gpu=cpu,model=frontier"):
        with pytest.raises(mp.PolicyError):
            mp.parse_arms(bad)


def test_auto_ontology_host_comes_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTO_ONTOLOGY_HOST", "https://onto.example.net:8443")
    arms = mp.parse_arms("retrieval=none,ontology=auto_ontology,gpu=cpu,model=nemotron")
    policy = _roundtrip(arms, tmp_path)
    rule = policy["network_policies"]["auto_ontology"]
    assert rule["endpoints"][0]["host"] == "onto.example.net" and rule["endpoints"][0]["port"] == 8443
    assert "onto.example.net" in mp.summarize(policy)["allowed_network"][PYTHON]


def test_cli_writes_policy_and_prints_sha(tmp_path):
    out = tmp_path / "policy.yaml"
    res = subprocess.run([sys.executable, str(MAKE_POLICY), "--arms",
                          "retrieval=nemotron,ontology=schema,gpu=cpu,model=frontier",
                          "--run", str(tmp_path / "run"), "--out", str(out)],
                         capture_output=True, text=True, check=True)
    assert res.stdout.startswith("policy_sha256=")
    sha = res.stdout.split()[0].split("=", 1)[1]
    body = yaml.safe_load(out.read_text())
    assert mp.policy_sha256(body) == sha
    assert set(body) <= {"version", "filesystem_policy", "landlock", "process", "network_policies", "network_middlewares"}
    bad = subprocess.run([sys.executable, str(MAKE_POLICY), "--arms", "retrieval=x,ontology=schema,gpu=cpu,model=frontier"],
                         capture_output=True, text=True)
    assert bad.returncode == 2 and "unknown value" in bad.stderr
