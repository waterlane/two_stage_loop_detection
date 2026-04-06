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
        normal = eigvecs[:, 0]
        normals[i] = normal

    norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
    normals = normals / norms
    return normals.astype(np.float32)


def compute_knn_indices(points: np.ndarray, k: int) -> np.ndarray:
    n = len(points)
    if n == 0:
        return np.zeros((0, k), dtype=np.int64)
    query_k = min(k, n)
    nbrs = NearestNeighbors(n_neighbors=query_k, algorithm="kd_tree")
    nbrs.fit(points)
    _, indices = nbrs.kneighbors(points)
    if query_k < k:
        pad = np.repeat(indices[:, -1:], k - query_k, axis=1)
        indices = np.concatenate([indices, pad], axis=1)
    return indices.astype(np.int64)


def compute_centroid_offset_scores(points: np.ndarray, k: int = 32, include_self: bool = False) -> np.ndarray:
    n = len(points)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    if n == 1:
        return np.zeros(1, dtype=np.float32)

    query_k = min(k + int(not include_self), n)
    nbrs = NearestNeighbors(n_neighbors=query_k, algorithm="kd_tree")
    nbrs.fit(points)
    _, indices = nbrs.kneighbors(points)

    scores = np.zeros(n, dtype=np.float32)
    for i in range(n):
        idx = indices[i]
        if not include_self:
            idx = idx[idx != i]
        if idx.size == 0:
            continue
        centroid = points[idx].mean(axis=0)
        scores[i] = np.linalg.norm(points[i] - centroid)
    return scores


def compute_surface_offset_scores(points: np.ndarray, normals: np.ndarray, k: int = 32, cos_thresh: float = 0.8) -> np.ndarray:
    n = len(points)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    nbrs = NearestNeighbors(n_neighbors=min(k * 3, n), algorithm="kd_tree")
    nbrs.fit(points)
    _, indices = nbrs.kneighbors(points)

    scores = np.zeros(n, dtype=np.float32)
    for i in range(n):
        ni = normals[i]
        candidates = indices[i]

        valid = []
        for j in candidates:
            if float(np.dot(ni, normals[j])) > cos_thresh:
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
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    if n == 1:
        return np.zeros(1, dtype=np.float32)

    query_k = min(k + 1, n)
    nbrs = NearestNeighbors(n_neighbors=query_k, algorithm="kd_tree")
    nbrs.fit(points)
    dist, indices = nbrs.kneighbors(points)

    scores = np.zeros(n, dtype=np.float32)
    for i in range(n):
        neigh_dist = dist[i]
        neigh_idx = indices[i]
        keep = neigh_idx != i
        neigh_dist = neigh_dist[keep]
        if neigh_dist.size == 0:
            continue
        scores[i] = float(neigh_dist.mean())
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


def select_top_indices(scores: np.ndarray, select_ratio: float = 0.05, top_n: int = 0) -> np.ndarray:
    n = len(scores)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if top_n > 0:
        keep_count = min(max(top_n, 1), n)
    else:
        keep_count = min(max(int(np.ceil(n * select_ratio)), 1), n)
    order = np.argsort(scores)[::-1]
    return order[:keep_count].astype(np.int64)


def dilate_indices(seed_idx: np.ndarray, knn_indices: np.ndarray, hops: int = 1) -> np.ndarray:
    if seed_idx.size == 0:
        return seed_idx.astype(np.int64)
    selected = np.zeros(knn_indices.shape[0], dtype=np.bool_)
    selected[seed_idx] = True
    frontier = selected.copy()
    for _ in range(max(hops, 0)):
        next_mask = selected.copy()
        frontier_idx = np.where(frontier)[0]
        if frontier_idx.size == 0:
            break
        expanded = knn_indices[frontier_idx].reshape(-1)
        next_mask[expanded] = True
        frontier = next_mask & ~selected
        selected = next_mask
    return np.where(selected)[0].astype(np.int64)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare a high-recall coarse boundary candidate CSV set")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory of original CSV files")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save candidate CSV files")
    parser.add_argument("--k", type=int, default=32, help="K for local geometry features")
    parser.add_argument("--select-ratio", type=float, default=0.03, help="Initial top ratio of coarse seeds to keep")
    parser.add_argument("--top-n", type=int, default=0, help="Optional fixed number of coarse seeds to keep")
    parser.add_argument("--boundary-threshold", type=float, default=0.005, help="Ground-truth distance threshold for 0/1 labels")
    parser.add_argument("--include-self", action="store_true", help="Include query point in centroid computation")
    parser.add_argument("--cos-thresh", type=float, default=0.8, help="Cosine threshold for surface-aware neighborhood filtering")
    parser.add_argument("--density-k", type=int, default=16, help="K for local density score")
    parser.add_argument("--dilate-hops", type=int, default=1, help="Neighbor expansion hops for candidate dilation")
    parser.add_argument("--ensure-positive-labels", action=argparse.BooleanOptionalAction, default=True, help="Always keep positive-labeled points when distance labels exist")
    parser.add_argument("--max-candidate-ratio", type=float, default=0.35, help="Soft upper bound for candidate ratio, ignoring mandatory positives")
    parser.add_argument(
        "--fixed-test-ply-dir",
        type=str,
        default="",
        help="Optional directory of *.ply files. Matching stem CSVs are forced into test split.",
    )
    parser.add_argument(
        "--split-dir",
        type=str,
        default="",
        help="Optional directory to save train_files.txt and test_files.txt",
    )
    return parser.parse_args()


def export_split_files(train_files: list[Path], test_files: list[Path], split_dir: Path) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    train_manifest = split_dir / "train_files.txt"
    test_manifest = split_dir / "test_files.txt"
    train_manifest.write_text("".join(f"{p}\n" for p in train_files), encoding="utf-8")
    test_manifest.write_text("".join(f"{p}\n" for p in test_files), encoding="utf-8")
    print(f"Saved train split to {train_manifest}")
    print(f"Saved test split to {test_manifest}")


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        raise RuntimeError(f"No CSV files found in {input_dir}")

    summary_rows = []
    produced_csv_paths: list[Path] = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        points = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
        distance = df["distance"].to_numpy(dtype=np.float32)
        labels = (distance <= args.boundary_threshold).astype(np.int64)

        centroid_scores = compute_centroid_offset_scores(points, k=args.k, include_self=args.include_self)
        normals = estimate_normals(points, k=args.k)
        surface_scores = compute_surface_offset_scores(points, normals, k=args.k, cos_thresh=args.cos_thresh)
        density_scores = compute_density_scores(points, k=args.density_k)

        combined_scores = (
            0.4 * robust_scale(centroid_scores)
            + 0.35 * robust_scale(surface_scores)
            + 0.25 * robust_scale(density_scores)
        ).astype(np.float32)

        seed_idx = select_top_indices(
            combined_scores,
            select_ratio=args.select_ratio,
            top_n=args.top_n,
        )

        knn_indices = compute_knn_indices(points, k=args.k)
        selected_idx = dilate_indices(seed_idx, knn_indices, hops=args.dilate_hops)

        mandatory_idx = np.where(labels > 0)[0] if args.ensure_positive_labels else np.zeros(0, dtype=np.int64)
        if mandatory_idx.size > 0:
            selected_idx = np.unique(np.concatenate([selected_idx, mandatory_idx], axis=0)).astype(np.int64)

        if args.max_candidate_ratio > 0:
            max_keep = max(int(np.ceil(len(df) * args.max_candidate_ratio)), mandatory_idx.size)
            if selected_idx.size > max_keep:
                mandatory_set = set(mandatory_idx.tolist())
                keep_mask = np.array([idx in mandatory_set for idx in selected_idx], dtype=np.bool_)
                mandatory_part = selected_idx[keep_mask]
                optional_part = selected_idx[~keep_mask]
                optional_part = optional_part[np.argsort(combined_scores[optional_part])[::-1]]
                extra_keep = max_keep - mandatory_part.size
                if extra_keep > 0:
                    selected_idx = np.unique(np.concatenate([mandatory_part, optional_part[:extra_keep]], axis=0)).astype(np.int64)
                else:
                    selected_idx = np.unique(mandatory_part).astype(np.int64)

        selected_idx = np.unique(selected_idx).astype(np.int64)
        selected_idx = selected_idx[np.argsort(combined_scores[selected_idx])[::-1]]

        candidate_df = df.iloc[selected_idx].copy()
        candidate_df["coarse_score"] = combined_scores[selected_idx]
        candidate_df["centroid_score"] = centroid_scores[selected_idx]
        candidate_df["surface_score"] = surface_scores[selected_idx]
        candidate_df["density_score"] = density_scores[selected_idx]
        candidate_df["coarse_rank"] = range(len(candidate_df))
        candidate_df["label"] = (candidate_df["distance"] <= args.boundary_threshold).astype("int64")

        out_path = output_dir / csv_path.name
        candidate_df.to_csv(out_path, index=False)
        produced_csv_paths.append(out_path)

        positive_total = int(labels.sum())
        positive_kept = int(candidate_df["label"].sum())
        recall = float(positive_kept / positive_total) if positive_total > 0 else 1.0

        summary_rows.append(
            {
                "file": csv_path.name,
                "total_points": len(df),
                "candidate_points": len(candidate_df),
                "positive_total": positive_total,
                "positive_kept": positive_kept,
                "positive_recall": recall,
                "candidate_ratio": len(candidate_df) / max(len(df), 1),
                "seed_points": int(seed_idx.size),
            }
        )

        print(
            f"{csv_path.name}: total={len(df)}, candidates={len(candidate_df)}, "
            f"positives={positive_kept}/{positive_total}, recall={recall:.4f}"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "prepare_summary.csv", index=False)
    print(f"Saved candidate CSVs to {output_dir}")
    if len(summary_df) > 0:
        print(f"Mean positive recall: {summary_df['positive_recall'].mean():.6f}")
        print(f"Min positive recall: {summary_df['positive_recall'].min():.6f}")

    if args.fixed_test_ply_dir:
        test_ply_dir = Path(args.fixed_test_ply_dir)
        if not test_ply_dir.is_dir():
            raise FileNotFoundError(f"fixed_test_ply_dir not found: {test_ply_dir}")

        test_stems = {p.stem for p in test_ply_dir.glob("*.ply")}
        if not test_stems:
            raise RuntimeError(f"No .ply files found in {test_ply_dir}")

        produced_csv_paths = sorted(produced_csv_paths)
        test_files = [p for p in produced_csv_paths if p.stem in test_stems]
        train_files = [p for p in produced_csv_paths if p.stem not in test_stems]

        if not test_files:
            raise RuntimeError("No generated CSV matched fixed-test ply stems")
        if not train_files:
            print("[WARN] All generated CSV matched fixed-test set; train split is empty.")

        if args.split_dir:
            export_split_files(train_files, test_files, Path(args.split_dir))
        else:
            export_split_files(train_files, test_files, output_dir)

        print(f"Split by fixed test set: train={len(train_files)}, test={len(test_files)}")


if __name__ == "__main__":
    main()