#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Example command. Update paths to your local data/checkpoint layout.
PYTHONPATH="${ROOT_DIR}/src" python -m stage2.train \
  --train-files /path/to/train_files.txt \
  --val-files /path/to/val_files.txt \
  --output-dir "${ROOT_DIR}/outputs/stage2" \
  --epochs 50 --lr 1e-3 --device cuda --num-points 2048 --embed-dim 32 --hidden-dim 128 \
  --use-boundary-mask-fp --noise-fn-rate 0.0 --noise-fp-rate 0.0 --noise-sample-ratio 0.0 --amp
