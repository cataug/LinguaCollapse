#!/usr/bin/env bash

set -euo pipefail

cd /home/tahiti/LinguaCollapse

export LINGUA_PYTHON=/home/tahiti/Forensics/.venv/bin/python
export PYTHONPATH="$PWD/.compat:$PWD"
export PYTHONNOUSERSITE=1

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

export CUDA_VISIBLE_DEVICES="${LC_GPU:-0}"

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8

export LC_BATCH="${LC_BATCH:-8}"
export LC_RETRY_QA="${LC_RETRY_QA:-1}"

mkdir -p LOGS

exec 9>LOGS/repair_final.lock

flock -n 9 || {
    echo "ERROR: LinguaCollapse repair already running"
    exit 1
}

"$LINGUA_PYTHON" -u revision/repair_final.py \
    2>&1 | tee -a LOGS/repair_final.log

