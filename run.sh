#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
if [[ -n "${LINGUA_PYTHON:-}" ]]; then PY="$LINGUA_PYTHON"
elif [[ -x "$HOME/Forensics/.venv/bin/python" ]]; then PY="$HOME/Forensics/.venv/bin/python"
elif [[ -x "$HOME/Forensics/.venv_forensics/bin/python" ]]; then PY="$HOME/Forensics/.venv_forensics/bin/python"
elif [[ -x "$HOME/RIFT/.venv/bin/python" ]]; then PY="$HOME/RIFT/.venv/bin/python"
else PY="$(command -v python3)"; fi
cmd="${1:-help}"; shift || true
case "$cmd" in
  smoke|fast|pilot|full|mock) exec "$PY" -m linguacollapse.cli all --profile "$cmd" "$@";;
  test) exec "$PY" -m unittest discover -s tests -v "$@";;
  doctor|prepare|plan|generate|monitor|analyze|export) exec "$PY" -m linguacollapse.cli "$cmd" "$@";;
  help|-h|--help) cat <<'HELP'
Usage: bash run.sh {doctor|prepare|plan|generate|monitor|analyze|export|smoke|fast|pilot|full|mock|test} [options]
Examples:
   bash run.sh doctor
   bash run.sh mock
   bash run.sh smoke
   bash run.sh fast
   bash run.sh pilot
   bash run.sh monitor --profile pilot --watch
   bash run.sh generate --profile pilot --retry-failed
   bash run.sh analyze --profile pilot
   bash run.sh full
   bash run.sh test
   bash run.sh prepare --profile full --offline-data
Custom settings must be repeated exactly for prepare/plan/generate.
Analysis/monitor use the saved manifest, no need to repeat experiment settings.
HELP
  ;;
  *) echo "Unknown command: $cmd" >&2;exit 2;;
esac
