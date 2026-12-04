#!/usr/bin/env bash
# CPU-only CodecMem tubelet toy: unit checks, seeds 0/1/2, breakpoints, plot, still, MP4.
#   python3 -m venv .venv && source .venv/bin/activate
#   pip install -r requirements.txt
#   ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
python3 src/tests_codec.py
python3 src/run_experiment.py "$@"
if [[ "${1:-}" == "--smoke" ]]; then
  echo "smoke only"
  exit 0
fi
python3 src/analyze.py
python3 src/make_media.py
if [[ -d ../../docs/assets ]]; then
  cp -f artifacts/codecmem-warp-tubelets.png ../../docs/assets/codecmem-warp-tubelets.png
  cp -f artifacts/codecmem-warp-tubelets.mp4 ../../docs/assets/codecmem-warp-tubelets.mp4
fi
echo "done"
