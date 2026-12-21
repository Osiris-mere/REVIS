#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2
python -m unittest -v
python experiment.py --train "${COCO:?}/train2014" --val "$COCO/val2014" --pope "${POPE:?}/output/coco" --out "${OUT:-runs/full}" "$@"
