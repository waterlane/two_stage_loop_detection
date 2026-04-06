#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Example command. Update paths to your local data/checkpoint layout.
PYTHONPATH="${ROOT_DIR}/src" python -m stage2.compare_testset_loops \
  --test-files /path/to/test_files.txt \
  --checkpoint /path/to/best.pt \
  --candidate-ply-dir /path/to/test_candidates_ply \
  --output-dir "${ROOT_DIR}/outputs/testset_loop_comparison" \
  --device cuda --eps 0.35 --min-samples 20 --candidate-match-tol 1e-5 --export-loops
