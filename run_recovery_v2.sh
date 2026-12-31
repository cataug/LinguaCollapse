#!/usr/bin/env bash
set -euo pipefail

cd /home/tahiti/LinguaCollapse

export LINGUA_PYTHON=/home/tahiti/Forensics/.venv/bin/python
export PYTHONPATH="$PWD/.compat:$PWD"
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export MPLBACKEND=Agg
export LC_CPU_THREADS=8

mkdir -p LOGS

RUN=outputs/confirm_acl_v2

echo "========== LINGUACOLLAPSE V2 RECOVERY =========="
date
nvidia-smi

for STAGE in screen judge
do
    echo "========== $STAGE =========="

    "$LINGUA_PYTHON" -u \
        revision/final_acl_v2.py \
        "$STAGE" \
        --run "$RUN" \
        --batch 8
done

"$LINGUA_PYTHON" -u \
    revision/final_acl_v2.py \
    status \
    --run "$RUN"

echo "========== RECOVERY FINISHED =========="
date
