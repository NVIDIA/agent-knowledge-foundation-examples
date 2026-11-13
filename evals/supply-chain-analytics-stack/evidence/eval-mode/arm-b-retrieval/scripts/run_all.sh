#!/bin/sh
# Re-run the full pipeline (CPU controls; see outputs/runtime_receipt.json)
set -e
cd "$(dirname "$0")"
for s in s00_runtime_probe s01_doc_retrieval s02_prepare s03_current_plan s04_exposure s05_forecast s06_allocate s07_scenarios s08_final; do
  echo "== $s"; python3.12 $s.py > /dev/null
done
