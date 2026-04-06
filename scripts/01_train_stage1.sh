#!/usr/bin/env bash
set -euo pipefail

# Stage-1 training script (template)
# Update DATA_DIR and FIXED_TEST_DIR to your own dataset locations.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/outputs/stage1}"

DATA_DIR="${DATA_DIR:-/path/to/stage1_prepared_csv_dir}"
FIXED_TEST_DIR="${FIXED_TEST_DIR:-/path/to/fixed_test_csv_dir}"

mkdir -p "${OUT_DIR}" "${OUT_DIR}/splits" "${OUT_DIR}/test_candidates"

PYTHONPATH="${ROOT_DIR}/src" python "${ROOT_DIR}/src/stage1/train_pointnetpp_coarse_classifier.py" \
  --data-dir "${DATA_DIR}" \
  --output "${OUT_DIR}/model_coarse_cls_best.pth" \
  --epochs 30 \
  --batch-size 256 \
  --num-workers 8 \
  --lr 1e-3 \
  --eval-threshold 0.5 \
  --best-metric f1 \
  --small-k 16 \
  --large-k 32 \
  --seed 42 \
  --fixed-test-dir "${FIXED_TEST_DIR}" \
  --split-dir "${OUT_DIR}/splits" \
  --export-test-dir "${OUT_DIR}/test_candidates"

echo "[DONE] Stage-1 model saved: ${OUT_DIR}/model_coarse_cls_best.pth"
