#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
mkdir -p LOGS
PY="${LINGUA_PYTHON:-/home/tahiti/Forensics/.venv/bin/python}"
[[ -x "$PY" ]] || { echo "Python not found: $PY; export LINGUA_PYTHON=/path/to/python"; exit 1; }
export PYTHONPATH="$PWD/.compat:$PWD"
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${LC_CPU_THREADS:-8}" MKL_NUM_THREADS="${LC_CPU_THREADS:-8}" OPENBLAS_NUM_THREADS="${LC_CPU_THREADS:-8}"
stage="${1:-status}"
if [[ "$stage" == "analyze" || "$stage" == "legacy" || "$stage" == "prepare" || "$stage" == "status" || "$stage" == "selftest" ]]; then
    export CUDA_VISIBLE_DEVICES=""
else
    export CUDA_VISIBLE_DEVICES="${LC_GPU:-0}"
fi
"$PY" -m py_compile revision/final_acl.py
"$PY" -u revision/final_acl.py "$@" 2>&1 | tee -a "LOGS/final_acl_${stage}.log"
