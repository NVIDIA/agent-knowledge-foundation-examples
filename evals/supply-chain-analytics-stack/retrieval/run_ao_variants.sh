#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# W: an ontology-sql-eval checkout with .env and .venv; R: where results go.
W=${OSE:?set OSE to an ontology-sql-eval checkout}; R=${RESULTS_DIR:-$PWD/retrieval-eval}; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p $R; cd $W
for v in old new new-prefixed; do
  d=auto_ontology_wwi_${v//-/_}
  env -i HOME=$HOME PATH=$PATH sh -c "set -a; . ./.env; set +a; export OSE=$W POSTGRES_DATABASE=$d; .venv/bin/python scripts/migrate_catalog.py && .venv/bin/python $HERE/ao_variant.py $v ingest /dev/null && .venv/bin/python $HERE/ao_variant.py $v eval $R/ao-$v.json" > $R/ao-$v.log 2>&1
  echo "$v exit=$?" >> $R/ao-status.txt
done
