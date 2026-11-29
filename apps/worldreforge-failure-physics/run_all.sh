#!/usr/bin/env bash
# CPU-only WorldReforge analogue: perturbed grasps, three data diets,
# seeds 0/1/2, breakpoints, tables, plot, still, and a short clip.
#   python3 -m venv .venv && source .venv/bin/activate
#   pip install -r requirements.txt
#   ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
python3 src/run_experiment.py "$@"
if [[ "${1:-}" == "--smoke" || "${1:-}" == "--probe" ]]; then
  echo "smoke or probe only"
  exit 0
fi
python3 src/analyze.py
python3 src/make_media.py
if [[ -d ../../docs/assets ]]; then
  cp -f artifacts/worldreforge-failure-physics.png ../../docs/assets/worldreforge-failure-physics.png
  cp -f artifacts/worldreforge-failure-physics.mp4 ../../docs/assets/worldreforge-failure-physics.mp4
fi
echo "done"
