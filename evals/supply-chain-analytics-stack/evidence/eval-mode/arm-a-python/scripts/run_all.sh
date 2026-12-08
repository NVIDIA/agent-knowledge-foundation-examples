#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Runs the analysis in question order (each step consumes the previous outputs).
set -e
cd "$(dirname "$0")"; mkdir -p ../logs
for s in q1_inputs q2_current_plan q3_exposure q4_forecast q4_allocate q5_scenarios q6_recommend checkpoints; do
  echo "== $s"; python3.12 $s.py > ../logs/$s.txt 2>&1
done
