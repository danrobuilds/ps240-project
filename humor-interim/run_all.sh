#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
weight_path="${1:?Pass the local SigLIP 2 snapshot directory}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
.venv/bin/python run_local.py "$weight_path"
.bootstrap/bin/uv pip freeze --python .venv/bin/python > results/environment.txt
.venv/bin/python paired_analysis.py daniel-repo/outputs/predictions/siglip2_ridge_test.csv
.venv/bin/python pair_example.py
.venv/bin/python check_scores.py
