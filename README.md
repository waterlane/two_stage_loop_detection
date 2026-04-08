# Two-Stage Loop Extraction For Curve Fitting And Mesh Cutting

This repository is a showcase of a two-stage loop extraction pipeline focused on the core task of finding clean cutting loops from noisy surface samples.

## Showcase

If you want the README to communicate the contribution quickly, use a single horizontal 4-panel image with this story:

1. Point cloud
2. Reconstruction result
3. Cutting lines
4. Final cut result

### Suggested figure layout

Use one horizontal image as the main README showcase, and keep the single-panel versions in case you want to zoom into a specific step.

<p align="center">
	<img src="docs/showcase_row.png" width="100%" />
</p>

The individual panels are also available in `docs/`:

- `showcase_pointcloud.png`: the dense surface point cloud
- `showcase_reconstruction.png`: the reconstructed mesh used for loop visualization
- `showcase_cutting_lines.png`: fitted cutting lines rendered over mesh
- `showcase_final_mesh.png`: final cut mesh rendered as triangles

If you want to emphasize your actual contribution, add one sentence below the figure:

> The main contribution of this repository is robust loop extraction and loop refinement for downstream mesh cutting, rather than the final cutting itself.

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
- `docs`: figures used by the README showcase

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
- This showcase repository focuses on method presentation and reproducibility.

## Suggested GitHub Presentation Flow

1. Put one showcase figure block into `docs/` and reference it in the README.
2. Add one failure-case comparison figure if you want to show robustness.
3. Add a short sentence describing that the main goal is loop extraction for cutting, not only the final cut mesh.
