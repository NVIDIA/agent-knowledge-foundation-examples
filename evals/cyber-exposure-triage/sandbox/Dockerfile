# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Sandbox image for the cyber-exposure-triage eval runs (task AG-04, CPU arm).
# Build from the repository root with this directory as the context (relay/ is in it) and the example as the named
# context "example" (for utilities/requirements.txt):
#   docker build -f evals/cyber-exposure-triage/sandbox/Dockerfile --build-context example=examples/cyber-exposure-triage \
#       -t cyber-triage-sandbox:cpu evals/cyber-exposure-triage/sandbox
# Pins (verified 2026-11-16): python:3.12.16-slim-bookworm and node:24.22.3-bookworm-slim exist
# on Docker Hub; @earendil-works/pi-coding-agent 0.84.0 exists on npm (engines node >= 22.19.0);
# NeMo Relay docs pin NEMO_RELAY_VERSION=0.11.0 and list `pip install nemo-relay-cli-bin` as a
# CLI install path (https://docs.nvidia.com/nemo/relay/latest/getting-started/installation.md).
# ASSUMED until the spike (SP-01/SP-03): that nemo-relay-cli-bin==0.11.0 is on PyPI and installs
# the `nemo-relay` executable at /usr/local/bin/nemo-relay (fallback: the documented
# curl | NEMO_RELAY_VERSION=0.11.0 sh installer with --install-dir /usr/local/bin); that
# `nemo-relay install pi` needs no network at build time.
# No credentials are baked in: keys arrive as OpenShell provider placeholders at run time.

ARG PYTHON_IMAGE=python:3.12.16-slim-bookworm
ARG NODE_IMAGE=node:24.22.3-bookworm-slim

FROM ${NODE_IMAGE} AS node

FROM ${PYTHON_IMAGE}
ARG PI_VERSION=0.84.0
ARG NEMO_RELAY_VERSION=0.11.0

LABEL org.opencontainers.image.title="cyber-exposure-triage sandbox (cpu)" \
      org.opencontainers.image.description="Pi coding agent behind NeMo Relay with Python 3.12 analytics, for OpenShell sandboxes" \
      ai.nvidia.akf.pi-coding-agent="${PI_VERSION}" \
      ai.nvidia.akf.nemo-relay="${NEMO_RELAY_VERSION}" \
      ai.nvidia.akf.python="3.12.16" \
      ai.nvidia.akf.node="24.22.3" \
      ai.nvidia.akf.gpu="false"

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Tools Pi expects (the OpenShell Pi tutorial installs fd and ripgrep so Pi does not download them).
RUN apt-get update \
    && apt-get install -y --no-install-recommends bash ca-certificates curl git ripgrep fd-find \
    && ln -s /usr/bin/fdfind /usr/local/bin/fd \
    && rm -rf /var/lib/apt/lists/*

# Node from the pinned official image; the real executable is /usr/local/bin/node, which is the
# path network rules must name (symlinks are not matched).
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx

# Pi coding agent, pinned (npm install line from the NeMo Relay Pi quick start).
RUN npm install --global --ignore-scripts "@earendil-works/pi-coding-agent@${PI_VERSION}" \
    && npm cache clean --force \
    && pi --version

# NeMo Relay CLI, pinned: the PyPI package first, else the documented installer into /usr/local/bin
# (the host spike SP-01 used the installer; SP-03 records which path the build took).
RUN (pip install "nemo-relay-cli-bin==${NEMO_RELAY_VERSION}" \
     || (curl -fsSL https://raw.githubusercontent.com/NVIDIA/NeMo-Relay/main/install.sh -o /tmp/nemo-relay-install.sh \
         && NEMO_RELAY_VERSION="${NEMO_RELAY_VERSION}" sh /tmp/nemo-relay-install.sh --install-dir /usr/local/bin \
         && rm /tmp/nemo-relay-install.sh)) \
    && test -x /usr/local/bin/nemo-relay && nemo-relay --version

# Python analytics stack for the CPU arm (file owned by another task; referenced by path).
COPY --from=example utilities/requirements.txt /opt/cyber-triage/requirements.txt
RUN pip install -r /opt/cyber-triage/requirements.txt

# Non-root user (uid 1000 matches policies/base.yaml process.run_as_user). /sandbox is the
# OpenShell workspace the runner uploads the run into; /sandbox-documents is the separate
# documents root that the policy grants only when retrieval != none; data/documents points at it.
RUN useradd --uid 1000 --user-group --create-home --shell /bin/bash sandbox \
    && mkdir -p /sandbox/data /sandbox-documents /home/sandbox/relay/logs \
    && ln -s /sandbox-documents /sandbox/data/documents \
    && chown -R sandbox:sandbox /sandbox /sandbox-documents /home/sandbox

# One Relay config per model arm (both arms are OpenAI-compatible at different hosts); the
# runner passes --config /home/sandbox/relay/config-<model arm>.toml.
COPY --chown=sandbox:sandbox relay/config-frontier.toml relay/config-nemotron.toml relay/plugins.toml /home/sandbox/relay/

USER sandbox
ENV HOME=/home/sandbox \
    PI_CODING_AGENT_DIR=/home/sandbox/.pi/agent \
    NEMO_RELAY_PI_FAIL=closed

# Pi's provider and model definitions for both agent arms (sandbox/pi/models.json): the key
# fields are environment references ($NVIDIA_API_KEY, $FRONTIER_MODEL_API_KEY), no value is baked in.
COPY --chown=sandbox:sandbox pi/models.json /home/sandbox/.pi/agent/models.json
# Pi's retry policy (sandbox/pi/settings.json): 12 agent-level retries from a 5 s base delay capped at 120 s, about 16 minutes
# of patience per error streak inside the run's wall-clock budget. Pi's defaults (3 retries from 2 s) gave up on the frontier
# provider's priority-quota 429s and on a Nemotron catalog 429 within seconds, and three FA-03 runs ended with no answer written
# (2026-11-23/24). A run that still hits the budget is recorded timed_out, never re-run with more time.
COPY --chown=sandbox:sandbox pi/settings.json /home/sandbox/.pi/agent/settings.json

# Install the Relay extension into Pi's agent directory for this user (nemo-relay install pi
# writes ~/.pi/agent/extensions/nemo-relay) and check it.
RUN nemo-relay install pi && nemo-relay doctor pi || true

WORKDIR /sandbox
