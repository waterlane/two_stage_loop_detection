from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from stage2.data import load_sample


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate loop clustering results")
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--pred", type=Path, required=True)
    return p.parse_args()


def purity_score(gt: np.ndarray, pred: np.ndarray) -> float:
    total = 0
    correct = 0
    for p in sorted(set(pred.tolist())):
        if p == -1:
            continue
        mask = pred == p
        if not np.any(mask):
            continue
        labels, counts = np.unique(gt[mask], return_counts=True)
        correct += int(counts.max())
        total += int(mask.sum())
    return float(correct / total) if total > 0 else 0.0


def main() -> None:
    args = parse_args()
    sample = load_sample(args.sample)
    pred = np.load(args.pred)
    pred_labels = pred["pred_cluster"].astype(np.int64)
    gt_labels = sample.instance_label.astype(np.int64)

    valid = gt_labels >= 0
    if not np.any(valid):
        raise RuntimeError("no valid GT instance labels")

    gt = gt_labels[valid]
    pr = pred_labels[valid]

    ari = adjusted_rand_score(gt, pr)
    nmi = normalized_mutual_info_score(gt, pr)
    purity = purity_score(gt, pr)
    cand_recall = float(np.mean(pred["candidate_mask"].astype(np.bool_)[valid])) if "candidate_mask" in pred else float("nan")

    print(f"ARI: {ari:.6f}")
    print(f"NMI: {nmi:.6f}")
    print(f"Purity: {purity:.6f}")
    print(f"CandidateRecall: {cand_recall:.6f}")


if __name__ == "__main__":
    main()
