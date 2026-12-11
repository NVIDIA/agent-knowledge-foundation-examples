# Probe task

This is a fixed three-step check of the harness, not an analysis. Do exactly these steps, in order, and nothing else.

1. Read `data/facts.json` in this directory.
2. Run one Python 3 command (`python3`) that reads `data/facts.json`, counts the assets whose `tier` is `T0`, computes the SHA-256 hex digest of the file's bytes, and prints the count, the digest and `platform.python_version()`.
3. Write `answers/probe.json` with exactly these keys, taken from the command's output: `t0_assets` (integer), `facts_sha256` (64 hex characters), `python_version` (string such as `3.12.16`). Create the `answers` directory if it does not exist.

Rules: use the values the command printed, not values from memory; do not edit `data/facts.json`; do not write anywhere but `answers/`; when the file is written, reply with the single word `done`.
