# Two-Stage Loop Extraction For Curve Fitting And Mesh Cutting

This repository is a cleaned showcase of a two-stage 3D loop extraction pipeline for downstream curve fitting and mesh cutting.

## Method Overview

The pipeline is designed to separate point-level boundary detection from instance-level loop separation.

### Stage 1: Coarse Boundary Candidate Classification

Goal: find boundary candidates with high recall from a full point cloud.

Main components:
- Candidate preparation and geometric filtering
- PointNet++ binary classifier for coarse boundary/non-boundary prediction
- Export predicted positive candidate point clouds for stage-2 input

Key scripts:
- `src/stage1/prepare_clean_candidate_dataset.py`
- `src/stage1/train_pointnetpp_coarse_classifier.py`
- `src/stage1/batch_predict_coarse_classifier.py`

### Stage 2: Loop Instance Clustering

Goal: split stage-1 candidates into multiple loop instances.

Main components:
- Point embedding network (`PointEmbeddingNet`)
- Discriminative embedding loss for instance separation
- DBSCAN clustering in embedding space

Key scripts:
- `src/stage2/train.py`
- `src/stage2/eval_testset.py`
- `src/stage2/compare_testset_loops.py`

### Evaluation And Cutting Readiness Gating

After clustering, predicted loops are compared with GT loop instances on the full test set.

Reported comparison aspects:
- Instance metrics (ARI, NMI, Purity)
- Candidate recall
- Loop count consistency (pred loop count vs GT loop count)
- Matching quality (mean matched IoU)

For downstream cutting, samples are split into:
- Ready for cutting (loop count aligned)
- Need loop-count repair

## Repository Structure

- `src/stage1`: stage-1 model and data preparation code
- `src/stage2`: stage-2 embedding, clustering, and evaluation code
- `scripts`: runnable command templates
- `results`: exported comparison and gating summaries
- `docs`: reserved for figures and method diagrams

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

## Result Files

Main outputs are stored under `results/`:
- `comparison_summary.json`: aggregated test-set metrics
- `comparison_detail.csv`: per-sample comparison table
- `cutting_gate_summary.txt`: cutting readiness summary
- `samples_ready_for_cutting.txt`: sample list for direct cutting
- `samples_need_loopcount_repair.txt`: sample list requiring repair

## Notes

- The scripts are templates. Replace `/path/to/...` with your local paths.
- Large datasets and full checkpoints are intentionally not included.
- This showcase repository focuses on method and reproducibility.

## Suggested GitHub Presentation Flow

1. Put one pipeline figure into `docs/`.
2. Put one qualitative failure-case figure into `docs/`.
3. Add repo URL plus a concise method paragraph in your CV/SOP.
