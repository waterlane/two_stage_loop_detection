# Two-Stage Loop Extraction For Curve Fitting And Mesh Cutting

This repository is a cleaned showcase version of a two-stage pipeline:
1. Stage-1 coarse boundary candidate classification
2. Stage-2 loop instance clustering
3. Full-testset loop-vs-GT comparison and cutting-readiness gating

## Repository Structure

- `src/stage1`: stage-1 model and data preparation code
- `src/stage2`: stage-2 embedding, clustering, and evaluation code
- `scripts`: runnable command templates
- `results`: copied experiment summaries for presentation
- `docs`: reserved for figures and method diagrams

## Main Reported Results (Copied Snapshot)

From `results/comparison_summary.json`:
- evaluated samples: 112
- ARI mean: 0.8666
- NMI mean: 0.9034
- Purity mean: 0.9606
- mean matched IoU: 0.9179

From `results/cutting_gate_summary.txt`:
- ready for cutting: 97 / 112
- need loop-count repair: 15 / 112
- ready ratio: 0.8661

## Quick Start

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Run stage-1 training (template)

```bash
bash scripts/01_train_stage1.sh
```

### 3) Run stage-2 training (template)

```bash
bash scripts/02_train_stage2.sh
```

### 4) Compare loops on the test set

```bash
bash scripts/03_compare_testset_loops.sh
```

## Notes

- The scripts are templates. Replace `/path/to/...` with your local paths.
- Large datasets and full checkpoints are intentionally not included.
- `results/` contains exported summary files for direct project presentation.

## Suggested GitHub Presentation Flow

1. Put one pipeline figure into `docs/`.
2. Put one qualitative failure-case figure into `docs/`.
3. Add the repo URL and the two summary metrics into your CV/SOP.
