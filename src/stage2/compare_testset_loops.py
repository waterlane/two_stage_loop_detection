from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from stage2.data import build_point_features, load_sample
from stage2.model import PointEmbeddingNet


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare predicted test-set loops against ground-truth loops")
    p.add_argument("--test-files", type=Path, required=True, help="Path to test file manifest (.txt)")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--candidate-ply-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--eps", type=float, default=0.35)
    p.add_argument("--min-samples", type=int, default=20)
    p.add_argument("--candidate-match-tol", type=float, default=1e-5)
    p.add_argument(
        "--use-boundary-mask",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use boundary_mask as candidate points when external candidate ply is unavailable",
    )
    p.add_argument("--export-loops", action="store_true", help="Export per-sample predicted and GT loop PLYs")
    return p.parse_args()


def load_manifest(path: Path) -> list[Path]:
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    files = [Path(x.strip()) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not files:
        raise RuntimeError(f"empty manifest: {path}")
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("manifest has missing files (showing first 10):\n" + "\n".join(missing[:10]))
    return files


def load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_external_candidate_mask(
    sample_name: str,
    sample_points: np.ndarray,
    candidate_ply_dir: Path,
    match_tol: float,
) -> tuple[np.ndarray, float, int]:
    ply_path = candidate_ply_dir / f"{sample_name}.ply"
    if not ply_path.is_file():
        raise FileNotFoundError(f"external candidate ply not found: {ply_path}")

    pcd = o3d.io.read_point_cloud(str(ply_path))
    ext_points = np.asarray(pcd.points, dtype=np.float64)
    mask = np.zeros((len(sample_points),), dtype=np.bool_)
    if ext_points.size == 0:
        return mask, 0.0, 0

    tree = cKDTree(sample_points.astype(np.float64))
    dist, idx = tree.query(ext_points, k=1, workers=-1)
    matched = idx[dist <= match_tol]
    if matched.size > 0:
        mask[np.unique(matched)] = True
    mapped_ratio = float(matched.size / len(ext_points))
    return mask, mapped_ratio, int(len(ext_points))


def purity_score(gt: np.ndarray, pred: np.ndarray) -> float:
    total = 0
    correct = 0
    for p in sorted(set(pred.tolist())):
        if p == -1:
            continue
        mask = pred == p
        if not np.any(mask):
            continue
        _, counts = np.unique(gt[mask], return_counts=True)
        correct += int(counts.max())
        total += int(mask.sum())
    return float(correct / total) if total > 0 else 0.0


def build_iou_matrix(gt_labels: np.ndarray, pred_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gt_ids = np.array(sorted([int(x) for x in set(gt_labels.tolist()) if int(x) >= 0]), dtype=np.int64)
    pred_ids = np.array(sorted([int(x) for x in set(pred_labels.tolist()) if int(x) >= 0]), dtype=np.int64)

    if gt_ids.size == 0 or pred_ids.size == 0:
        return gt_ids, pred_ids, np.zeros((gt_ids.size, pred_ids.size), dtype=np.float64)

    iou = np.zeros((gt_ids.size, pred_ids.size), dtype=np.float64)
    for i, gt_id in enumerate(gt_ids):
        gt_mask = gt_labels == gt_id
        gt_count = int(gt_mask.sum())
        for j, pred_id in enumerate(pred_ids):
            pred_mask = pred_labels == pred_id
            inter = int(np.sum(gt_mask & pred_mask))
            if inter == 0:
                continue
            union = gt_count + int(pred_mask.sum()) - inter
            iou[i, j] = float(inter / union) if union > 0 else 0.0
    return gt_ids, pred_ids, iou


def export_loop_plys(points: np.ndarray, labels: np.ndarray, out_dir: Path, prefix: str) -> list[dict[str, int | str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, int | str]] = []
    ids = [int(x) for x in sorted(set(labels.tolist())) if int(x) >= 0]
    palette = np.array(
        [
            [0.90, 0.20, 0.20],
            [0.20, 0.70, 0.30],
            [0.20, 0.45, 0.95],
            [0.95, 0.70, 0.15],
            [0.65, 0.25, 0.85],
            [0.15, 0.75, 0.75],
        ],
        dtype=np.float64,
    )

    for idx, label_id in enumerate(ids, start=1):
        mask = labels == label_id
        loop_points = points[mask]
        loop_colors = np.repeat(palette[(idx - 1) % len(palette)][None, :], len(loop_points), axis=0)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(loop_points.astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(loop_colors)
        ply_name = f"{prefix}_{idx}_label_{label_id}_n{len(loop_points)}.ply"
        o3d.io.write_point_cloud(str(out_dir / ply_name), pcd, write_ascii=True)
        records.append({"index": int(idx), "label_id": int(label_id), "n_points": int(len(loop_points)), "ply": ply_name})
    return records


def main() -> None:
    args = parse_args()
    test_files = load_manifest(args.test_files)
    if not args.candidate_ply_dir.is_dir():
        raise FileNotFoundError(f"candidate_ply_dir not found: {args.candidate_ply_dir}")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ckpt = load_checkpoint(args.checkpoint, device)
    cfg = ckpt.get("config", {})
    model = PointEmbeddingNet(
        in_dim=4,
        embed_dim=int(cfg.get("embed_dim", 32)),
        hidden_dim=int(cfg.get("hidden_dim", 128)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = args.output_dir / "pred_loops"
    gt_dir = args.output_dir / "gt_loops"
    sample_dir = args.output_dir / "samples"

    rows: list[dict[str, float | int | str]] = []

    with torch.inference_mode():
        for i, sample_path in enumerate(test_files, start=1):
            sample = load_sample(sample_path)
            candidate_mask, mapped_ratio, n_external = load_external_candidate_mask(
                sample_name=sample.sample_name,
                sample_points=sample.points,
                candidate_ply_dir=args.candidate_ply_dir,
                match_tol=args.candidate_match_tol,
            )
            if not np.any(candidate_mask):
                candidate_mask = sample.boundary_mask if args.use_boundary_mask or sample.boundary_mask.any() else np.ones(len(sample.points), dtype=np.bool_)

            candidate_idx = np.where(candidate_mask)[0]
            if len(candidate_idx) > 0:
                feats = build_point_features(sample.points[candidate_idx])
                emb = model(torch.from_numpy(feats).to(device)).cpu().numpy()
                pred = DBSCAN(eps=args.eps, min_samples=args.min_samples).fit_predict(emb)
            else:
                emb = np.empty((0, int(cfg.get("embed_dim", 32))), dtype=np.float32)
                pred = np.empty((0,), dtype=np.int64)

            full_pred = -np.ones((len(sample.points),), dtype=np.int64)
            full_pred[candidate_idx] = pred.astype(np.int64)

            gt_labels = sample.instance_label.astype(np.int64)
            valid = gt_labels >= 0
            gt = gt_labels[valid]
            pr = full_pred[valid]

            ari = adjusted_rand_score(gt, pr)
            nmi = normalized_mutual_info_score(gt, pr)
            pur = purity_score(gt, pr)
            cand_recall = float(np.mean(candidate_mask[valid])) if np.any(valid) else 0.0

            gt_ids, pred_ids, iou = build_iou_matrix(gt, pr)
            if gt_ids.size > 0 and pred_ids.size > 0:
                row_ind, col_ind = linear_sum_assignment(-iou)
                matched = [(int(gt_ids[r]), int(pred_ids[c]), float(iou[r, c])) for r, c in zip(row_ind, col_ind) if iou[r, c] > 0.0]
            else:
                matched = []

            matched_ious = [m[2] for m in matched]
            gt_best = iou.max(axis=1) if iou.size > 0 and iou.shape[1] > 0 else np.zeros((len(gt_ids),), dtype=np.float64)
            pred_best = iou.max(axis=0) if iou.size > 0 and iou.shape[0] > 0 else np.zeros((len(pred_ids),), dtype=np.float64)

            pred_cluster_ids = [int(x) for x in sorted(set(pr.tolist())) if int(x) >= 0]
            gt_cluster_ids = [int(x) for x in sorted(set(gt.tolist())) if int(x) >= 0]
            pred_cluster_sizes = [int(np.sum(pr == pid)) for pid in pred_cluster_ids]
            gt_cluster_sizes = [int(np.sum(gt == gid)) for gid in gt_cluster_ids]

            sample_out = sample_dir / sample.sample_name
            sample_out.mkdir(parents=True, exist_ok=True)
            if args.export_loops:
                pred_records = export_loop_plys(sample.points, full_pred, pred_dir / sample.sample_name, "pred_loop")
                gt_records = export_loop_plys(sample.points, gt_labels, gt_dir / sample.sample_name, "gt_loop")
            else:
                pred_records = []
                gt_records = []

            sample_report = {
                "sample": sample.sample_name,
                "ari": float(ari),
                "nmi": float(nmi),
                "purity": float(pur),
                "candidate_recall": float(cand_recall),
                "external_candidates": int(n_external),
                "external_mapped_ratio": float(mapped_ratio),
                "n_gt_loops": int(len(gt_cluster_ids)),
                "n_pred_loops": int(len(pred_cluster_ids)),
                "matched_loops": int(len(matched)),
                "missed_gt_loops": int(max(len(gt_cluster_ids) - len(matched), 0)),
                "extra_pred_loops": int(max(len(pred_cluster_ids) - len(matched), 0)),
                "mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
                "mean_best_iou_gt": float(np.mean(gt_best)) if gt_best.size > 0 else 0.0,
                "mean_best_iou_pred": float(np.mean(pred_best)) if pred_best.size > 0 else 0.0,
                "mean_matched_pred_to_gt_size_ratio": float(
                    np.mean([
                        int(np.sum(pr == pid)) / max(int(np.sum(gt == gid)), 1)
                        for gid, pid, _ in matched
                    ])
                ) if matched else 0.0,
                "mean_matched_gt_to_pred_size_ratio": float(
                    np.mean([
                        int(np.sum(gt == gid)) / max(int(np.sum(pr == pid)), 1)
                        for gid, pid, _ in matched
                    ])
                ) if matched else 0.0,
                "pred_cluster_sizes": json.dumps(pred_cluster_sizes),
                "gt_cluster_sizes": json.dumps(gt_cluster_sizes),
                "matches": json.dumps(
                    [
                        {
                            "gt_id": gid,
                            "pred_id": pid,
                            "iou": iou_val,
                            "gt_size": int(np.sum(gt == gid)),
                            "pred_size": int(np.sum(pr == pid)),
                        }
                        for gid, pid, iou_val in matched
                    ]
                ),
                "pred_records": json.dumps(pred_records),
                "gt_records": json.dumps(gt_records),
            }
            (sample_out / "comparison.json").write_text(json.dumps(sample_report, indent=2), encoding="utf-8")
            rows.append(sample_report)

            print(
                f"[{i}/{len(test_files)}] {sample.sample_name} "
                f"GT={len(gt_cluster_ids)} Pred={len(pred_cluster_ids)} Matched={len(matched)} "
                f"ARI={ari:.4f} NMI={nmi:.4f} Purity={pur:.4f} CandRec={cand_recall:.4f}"
            )

    if not rows:
        raise RuntimeError("no test samples were evaluated")

    def mean(k: str) -> float:
        return float(np.mean([float(r[k]) for r in rows]))

    summary = {
        "evaluated_samples": len(rows),
        "ari_mean": mean("ari"),
        "nmi_mean": mean("nmi"),
        "purity_mean": mean("purity"),
        "candidate_recall_mean": mean("candidate_recall"),
        "external_mapped_ratio_mean": mean("external_mapped_ratio"),
        "n_gt_loops_mean": mean("n_gt_loops"),
        "n_pred_loops_mean": mean("n_pred_loops"),
        "matched_loops_mean": mean("matched_loops"),
        "missed_gt_loops_mean": mean("missed_gt_loops"),
        "extra_pred_loops_mean": mean("extra_pred_loops"),
        "mean_matched_iou_mean": mean("mean_matched_iou"),
        "mean_best_iou_gt_mean": mean("mean_best_iou_gt"),
        "mean_best_iou_pred_mean": mean("mean_best_iou_pred"),
        "mean_matched_pred_to_gt_size_ratio_mean": mean("mean_matched_pred_to_gt_size_ratio"),
        "mean_matched_gt_to_pred_size_ratio_mean": mean("mean_matched_gt_to_pred_size_ratio"),
        "eps": float(args.eps),
        "min_samples": int(args.min_samples),
        "candidate_ply_dir": str(args.candidate_ply_dir),
        "candidate_match_tol": float(args.candidate_match_tol),
        "use_boundary_mask": bool(args.use_boundary_mask),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output_dir / "comparison_detail.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("=== LOOP COMPARISON SUMMARY ===")
    print(f"evaluated_samples: {summary['evaluated_samples']}")
    print(f"ARI_mean: {summary['ari_mean']:.6f}")
    print(f"NMI_mean: {summary['nmi_mean']:.6f}")
    print(f"Purity_mean: {summary['purity_mean']:.6f}")
    print(f"CandidateRecall_mean: {summary['candidate_recall_mean']:.6f}")
    print(f"GT loops mean: {summary['n_gt_loops_mean']:.6f}")
    print(f"Pred loops mean: {summary['n_pred_loops_mean']:.6f}")
    print(f"Matched loops mean: {summary['matched_loops_mean']:.6f}")
    print(f"Mean matched IoU: {summary['mean_matched_iou_mean']:.6f}")
    print(f"Summary JSON: {args.output_dir / 'comparison_summary.json'}")
    print(f"Detail CSV: {args.output_dir / 'comparison_detail.csv'}")


if __name__ == "__main__":
    main()