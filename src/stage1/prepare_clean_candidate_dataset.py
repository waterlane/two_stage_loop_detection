import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def estimate_normals(points: np.ndarray, k: int = 32) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if len(points) == 1:
        return np.zeros((1, 3), dtype=np.float32)

    nbrs = NearestNeighbors(n_neighbors=min(k, len(points)), algorithm="kd_tree")
    nbrs.fit(points)
    _, indices = nbrs.kneighbors(points)

    normals = np.zeros_like(points, dtype=np.float32)
    for i in range(len(points)):
        neighbors = points[indices[i]]
        centroid = neighbors.mean(axis=0)
        cov = (neighbors - centroid).T @ (neighbors - centroid)
        _, eigvecs = np.linalg.eigh(cov)
        normals[i] = eigvecs[:, 0]

    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
    return normals.astype(np.float32)


def compute_centroid_offset_scores(points: np.ndarray, k: int = 32) -> np.ndarray:
    n = len(points)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)

    nbrs = NearestNeighbors(n_neighbors=min(k + 1, n), algorithm="kd_tree")
    nbrs.fit(points)
    _, indices = nbrs.kneighbors(points)

    scores = np.zeros(n, dtype=np.float32)
    for i in range(n):
        idx = indices[i]
        idx = idx[idx != i]
        if idx.size == 0:
            continue
        centroid = points[idx].mean(axis=0)
        scores[i] = np.linalg.norm(points[i] - centroid)
    return scores


def compute_surface_offset_scores(
    points: np.ndarray,
    normals: np.ndarray,
    k: int = 32,
    cos_thresh: float = 0.8,
) -> np.ndarray:
    n = len(points)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    nbrs = NearestNeighbors(n_neighbors=min(k * 3, n), algorithm="kd_tree")
    nbrs.fit(points)
    _, indices = nbrs.kneighbors(points)

    scores = np.zeros(n, dtype=np.float32)
    for i in range(n):
        candidates = indices[i]
        valid = []
        for j in candidates:
            if float(np.dot(normals[i], normals[j])) > cos_thresh:
                valid.append(j)
            if len(valid) >= k:
                break

        if not valid:
            continue

        neighbors = points[valid]
        centroid = neighbors.mean(axis=0)
        scores[i] = np.linalg.norm(points[i] - centroid)

    return scores


def compute_density_scores(points: np.ndarray, k: int = 16) -> np.ndarray:
    n = len(points)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)

    nbrs = NearestNeighbors(n_neighbors=min(k + 1, n), algorithm="kd_tree")
    nbrs.fit(points)
    dist, indices = nbrs.kneighbors(points)

    scores = np.zeros(n, dtype=np.float32)
    for i in range(n):
        keep = indices[i] != i
        d = dist[i][keep]
        if d.size > 0:
            scores[i] = float(d.mean())
    return scores


def robust_scale(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x.astype(np.float32)
    lo = float(np.quantile(x, 0.05))
    hi = float(np.quantile(x, 0.95))
    if hi - lo < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    y = (x - lo) / (hi - lo)
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def select_voxel_coverage(points: np.ndarray, scores: np.ndarray, bins: int, per_voxel: int = 1) -> np.ndarray:
    if len(points) == 0 or bins <= 1 or per_voxel <= 0:
        return np.zeros(0, dtype=np.int64)

    min_xyz = points.min(axis=0)
    max_xyz = points.max(axis=0)
    scale = np.maximum(max_xyz - min_xyz, 1e-8)
    norm = (points - min_xyz[None, :]) / scale[None, :]
    vox = np.floor(norm * bins).astype(np.int64)
    vox = np.clip(vox, 0, bins - 1)
    cell_ids = vox[:, 0] + bins * (vox[:, 1] + bins * vox[:, 2])

    chosen: list[int] = []
    for cell_id in np.unique(cell_ids):
        idx = np.where(cell_ids == cell_id)[0]
        if idx.size == 0:
            continue
        order = idx[np.argsort(scores[idx])[::-1]]
        chosen.extend(order[:per_voxel].tolist())

    if not chosen:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.asarray(chosen, dtype=np.int64))


def select_top_indices(scores: np.ndarray, ratio: float = 0.2, top_n: int = 0) -> np.ndarray:
    n = len(scores)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if top_n > 0:
        keep = min(max(top_n, 1), n)
    else:
        keep = min(max(int(np.ceil(n * ratio)), 1), n)
    order = np.argsort(scores)[::-1]
    return order[:keep].astype(np.int64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare cleaner candidate CSVs by geometric scoring")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory of original CSV files")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save candidate CSV files")
    parser.add_argument("--k", type=int, default=32, help="K for local geometry features")
    parser.add_argument("--density-k", type=int, default=16, help="K for local density score")
    parser.add_argument("--cos-thresh", type=float, default=0.8, help="Cosine threshold for surface-aware filtering")
    parser.add_argument("--ratio", type=float, default=0.2, help="Candidate ratio to keep")
    parser.add_argument("--top-n", type=int, default=0, help="Optional fixed number of candidates to keep")
    parser.add_argument("--voxel-bins", type=int, default=0, help="Optional voxel bins for coverage seeds; 0 disables")
    parser.add_argument("--coverage-per-voxel", type=int, default=1, help="Seeds kept per voxel when voxel coverage is enabled")
    parser.add_argument("--weight-centroid", type=float, default=0.45, help="Weight for centroid-offset score")
    parser.add_argument("--weight-surface", type=float, default=0.35, help="Weight for surface-aware score")
    parser.add_argument("--weight-density", type=float, default=0.20, help="Weight for density score")
    parser.add_argument("--boundary-threshold", type=float, default=0.005, help="Ground-truth distance threshold for 0/1 labels")
    parser.add_argument("--save-components", action=argparse.BooleanOptionalAction, default=True, help="Save component scores to output CSV")
    parser.add_argument("--selection-mode", choices=["global", "voxel", "hybrid"], default="global", help="Candidate selection strategy")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        raise RuntimeError(f"No CSV files found in {input_dir}")

    summary_rows = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        if not all(c in df.columns for c in ["x", "y", "z", "distance"]):
            print(f"[WARN] skip {csv_path.name}, missing x/y/z/distance")
            continue

        points = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
        distance = df["distance"].to_numpy(dtype=np.float32)
        gt_mask = distance <= float(args.boundary_threshold)

        normals = estimate_normals(points, k=args.k)
        centroid_scores = compute_centroid_offset_scores(points, k=args.k)
        surface_scores = compute_surface_offset_scores(points, normals, k=args.k, cos_thresh=args.cos_thresh)
        density_scores = compute_density_scores(points, k=args.density_k)

        fused_score = (
            args.weight_centroid * robust_scale(centroid_scores)
            + args.weight_surface * robust_scale(surface_scores)
            + args.weight_density * robust_scale(density_scores)
        ).astype(np.float32)

        target_keep = args.top_n if args.top_n > 0 else int(np.ceil(len(df) * float(args.ratio)))
        target_keep = min(max(target_keep, 1), len(df))

        if args.selection_mode == "global":
            selected_idx = select_top_indices(fused_score, ratio=args.ratio, top_n=args.top_n)
        else:
            if args.voxel_bins <= 1:
                raise ValueError("selection-mode voxel/hybrid requires voxel-bins > 1")
            coverage_idx = select_voxel_coverage(
                points,
                fused_score,
                bins=args.voxel_bins,
                per_voxel=args.coverage_per_voxel,
            )
            if args.selection_mode == "voxel":
                if coverage_idx.size >= target_keep:
                    order = np.argsort(fused_score[coverage_idx])[::-1]
                    selected_idx = coverage_idx[order[:target_keep]]
                else:
                    selected_idx = coverage_idx
            else:
                seed_idx = select_top_indices(fused_score, ratio=args.ratio, top_n=args.top_n)
                selected_idx = np.unique(np.concatenate([coverage_idx, seed_idx], axis=0)).astype(np.int64)
                if selected_idx.size > target_keep:
                    order = np.argsort(fused_score[selected_idx])[::-1]
                    selected_idx = selected_idx[order[:target_keep]]
                elif selected_idx.size < target_keep:
                    remaining = np.setdiff1d(np.arange(len(df), dtype=np.int64), selected_idx, assume_unique=False)
                    if remaining.size > 0:
                        order = remaining[np.argsort(fused_score[remaining])[::-1]]
                        extra = order[: target_keep - selected_idx.size]
                        selected_idx = np.unique(np.concatenate([selected_idx, extra], axis=0)).astype(np.int64)

        selected_idx = np.unique(selected_idx).astype(np.int64)
        selected_idx = selected_idx[np.argsort(fused_score[selected_idx])[::-1]]

        out_df = df.iloc[selected_idx].copy()
        out_df["coarse_score"] = fused_score[selected_idx]
        if args.save_components:
            out_df["centroid_score"] = centroid_scores[selected_idx]
            out_df["surface_score"] = surface_scores[selected_idx]
            out_df["density_score"] = density_scores[selected_idx]
        out_df["coarse_rank"] = np.arange(len(out_df), dtype=np.int64)
        out_df["label"] = gt_mask[selected_idx].astype(np.int64)

        out_csv = output_dir / csv_path.name
        out_df.to_csv(out_csv, index=False)

        positive_total = int(gt_mask.sum())
        positive_kept = int(out_df["label"].sum())
        precision = float(positive_kept / len(out_df)) if len(out_df) > 0 else 0.0
        recall = float(positive_kept / positive_total) if positive_total > 0 else 1.0
        f1 = float(2 * precision * recall / (precision + recall + 1e-8))

        summary_rows.append(
            {
                "file": csv_path.name,
                "total_points": int(len(df)),
                "candidate_points": int(len(out_df)),
                "candidate_ratio": float(len(out_df) / max(len(df), 1)),
                "positive_total": positive_total,
                "positive_kept": positive_kept,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "selection_mode": args.selection_mode,
                "target_keep": int(target_keep),
            }
        )

        print(
            f"{csv_path.name}: total={len(df)}, candidates={len(out_df)}, "
            f"P={precision:.4f}, R={recall:.4f}, F1={f1:.4f}"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "prepare_summary.csv", index=False)

    if len(summary_df) > 0:
        print(f"Saved candidate CSVs to {output_dir}")
        print(f"Mean precision: {summary_df['precision'].mean():.6f}")
        print(f"Mean recall: {summary_df['recall'].mean():.6f}")
        print(f"Mean F1: {summary_df['f1'].mean():.6f}")


if __name__ == "__main__":
    main()