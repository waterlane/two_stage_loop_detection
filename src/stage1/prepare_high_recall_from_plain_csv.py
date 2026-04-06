import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import open3d as o3d
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors


def compute_knn_indices(points: np.ndarray, k: int) -> np.ndarray:
    n = len(points)
    if n == 0:
        return np.zeros((0, k), dtype=np.int64)
    qk = min(k, n)
    nbrs = NearestNeighbors(n_neighbors=qk, algorithm="kd_tree")
    nbrs.fit(points)
    _, idx = nbrs.kneighbors(points)
    if qk < k:
        pad = np.repeat(idx[:, -1:], k - qk, axis=1)
        idx = np.concatenate([idx, pad], axis=1)
    return idx.astype(np.int64)


def estimate_normals(points: np.ndarray, k: int = 32) -> np.ndarray:
    if len(points) <= 1:
        return np.zeros_like(points, dtype=np.float32)
    nbrs = NearestNeighbors(n_neighbors=min(k, len(points)), algorithm="kd_tree")
    nbrs.fit(points)
    _, indices = nbrs.kneighbors(points)
    normals = np.zeros_like(points, dtype=np.float32)
    for i in range(len(points)):
        neigh = points[indices[i]]
        c = neigh.mean(axis=0)
        cov = (neigh - c).T @ (neigh - c)
        _, evecs = np.linalg.eigh(cov)
        normals[i] = evecs[:, 0]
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
        c = points[idx].mean(axis=0)
        scores[i] = np.linalg.norm(points[i] - c)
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
        cand = indices[i]
        valid = []
        for j in cand:
            if float(np.dot(normals[i], normals[j])) > cos_thresh:
                valid.append(j)
            if len(valid) >= k:
                break
        if not valid:
            continue
        c = points[valid].mean(axis=0)
        scores[i] = np.linalg.norm(points[i] - c)
    return scores


def compute_density_scores(points: np.ndarray, k: int = 16) -> np.ndarray:
    n = len(points)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    nbrs = NearestNeighbors(n_neighbors=min(k + 1, n), algorithm="kd_tree")
    nbrs.fit(points)
    dist, idx = nbrs.kneighbors(points)
    scores = np.zeros(n, dtype=np.float32)
    for i in range(n):
        keep = idx[i] != i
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


def dilate_indices(seed_idx: np.ndarray, knn_indices: np.ndarray, hops: int = 1) -> np.ndarray:
    if seed_idx.size == 0:
        return np.zeros(0, dtype=np.int64)
    selected = np.zeros(knn_indices.shape[0], dtype=np.bool_)
    selected[seed_idx] = True
    frontier = selected.copy()
    for _ in range(max(hops, 0)):
        frontier_idx = np.where(frontier)[0]
        if frontier_idx.size == 0:
            break
        nxt = selected.copy()
        nxt[knn_indices[frontier_idx].reshape(-1)] = True
        frontier = nxt & ~selected
        selected = nxt
    return np.where(selected)[0].astype(np.int64)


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


def sample_boundary_points(mesh_path: Path, step: float = 0.0025) -> np.ndarray:
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    triangles = np.asarray(mesh.triangles, dtype=np.int64)
    if vertices.size == 0 or triangles.size == 0:
        return np.zeros((0, 3), dtype=np.float64)

    edges = np.concatenate(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]], axis=0
    )
    edges = np.sort(edges, axis=1)
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_edges = unique_edges[counts == 1]
    if boundary_edges.size == 0:
        return np.zeros((0, 3), dtype=np.float64)

    start = vertices[boundary_edges[:, 0]]
    end = vertices[boundary_edges[:, 1]]
    samples = [start, end]
    if step > 0:
        edge_vec = end - start
        edge_len = np.linalg.norm(edge_vec, axis=1)
        for i, length in enumerate(edge_len):
            if length <= step:
                continue
            inner_count = int(np.ceil(length / step)) - 1
            if inner_count <= 0:
                continue
            t = (np.arange(1, inner_count + 1, dtype=np.float64) / (inner_count + 1.0)).reshape(-1, 1)
            samples.append(start[i : i + 1] * (1.0 - t) + end[i : i + 1] * t)
    return np.unique(np.concatenate(samples, axis=0), axis=0)


def compute_boundary_distance_scores(points: np.ndarray, mesh_path: Path, step: float = 0.0025) -> np.ndarray:
    boundary_points = sample_boundary_points(mesh_path, step=step)
    if boundary_points.size == 0 or len(points) == 0:
        return np.zeros(len(points), dtype=np.float32)
    tree = cKDTree(boundary_points)
    dist, _ = tree.query(points.astype(np.float64), k=1)
    return dist.astype(np.float32)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare high-recall candidate CSVs from plain point CSVs")
    p.add_argument("--input-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--density-k", type=int, default=16)
    p.add_argument("--cos-thresh", type=float, default=0.8)
    p.add_argument("--seed-ratio", type=float, default=0.05)
    p.add_argument("--dilate-hops", type=int, default=1)
    p.add_argument("--max-candidate-ratio", type=float, default=0.35)
    p.add_argument("--voxel-bins", type=int, default=8)
    p.add_argument("--coverage-per-voxel", type=int, default=1)
    p.add_argument("--weight-centroid", type=float, default=0.4)
    p.add_argument("--weight-surface", type=float, default=0.35)
    p.add_argument("--weight-density", type=float, default=0.25)
    p.add_argument("--weight-boundary", type=float, default=0.0)
    p.add_argument(
        "--boundary-mesh-dir",
        type=str,
        default="",
        help="Optional dir of normalized OBJ files used to compute boundary distance scores",
    )
    p.add_argument("--boundary-sample-step", type=float, default=0.0025)
    p.add_argument(
        "--write-boundary-distance",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to write boundary_distance column to output CSV",
    )
    p.add_argument("--default-label", type=int, default=0, help="Fill label column for downstream compatibility")
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument(
        "--fixed-test-ply-dir",
        type=str,
        default="",
        help="Optional dir of .ply files; matching stems are forced into test split",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    boundary_mesh_dir = Path(args.boundary_mesh_dir) if args.boundary_mesh_dir else None
    if boundary_mesh_dir is not None and not boundary_mesh_dir.is_dir():
        raise RuntimeError(f"boundary mesh dir not found: {boundary_mesh_dir}")

    csv_files = sorted(p for p in input_dir.glob("*.csv") if p.name not in {"export_summary.csv", "prepare_summary.csv"})
    if not csv_files:
        raise RuntimeError(f"No CSV files found in {input_dir}")

    summary_rows = []
    out_paths: list[Path] = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        if not all(c in df.columns for c in ["x", "y", "z"]):
            print(f"[WARN] skip {csv_path.name}, missing x/y/z")
            continue

        points = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
        normals = estimate_normals(points, k=args.k)
        c_score = compute_centroid_offset_scores(points, k=args.k)
        s_score = compute_surface_offset_scores(points, normals, k=args.k, cos_thresh=args.cos_thresh)
        d_score = compute_density_scores(points, k=args.density_k)
        boundary_dist = None
        b_score = np.zeros(len(points), dtype=np.float32)
        if boundary_mesh_dir is not None:
            mesh_path = boundary_mesh_dir / f"{csv_path.stem}_normalized.obj"
            if not mesh_path.is_file():
                mesh_path = boundary_mesh_dir / f"{csv_path.stem}.obj"
            if mesh_path.is_file():
                boundary_dist = compute_boundary_distance_scores(points, mesh_path, step=args.boundary_sample_step)
                b_score = 1.0 - robust_scale(boundary_dist)
            else:
                print(f"[WARN] boundary mesh not found for {csv_path.name}")

        score = (
            args.weight_centroid * robust_scale(c_score)
            + args.weight_surface * robust_scale(s_score)
            + args.weight_density * robust_scale(d_score)
            + args.weight_boundary * b_score
        ).astype(np.float32)
        n = len(df)
        seed_keep = max(int(np.ceil(n * args.seed_ratio)), 1)
        score_seed_idx = np.argsort(score)[::-1][:seed_keep].astype(np.int64)
        coverage_seed_idx = select_voxel_coverage(points, score, bins=args.voxel_bins, per_voxel=args.coverage_per_voxel)
        mandatory_idx = np.unique(np.concatenate([score_seed_idx, coverage_seed_idx], axis=0)).astype(np.int64)

        knn_idx = compute_knn_indices(points, k=args.k)
        pool_idx = dilate_indices(mandatory_idx, knn_idx, hops=args.dilate_hops)

        max_keep = max(int(np.ceil(n * args.max_candidate_ratio)), 1)
        if mandatory_idx.size >= max_keep:
            order = np.argsort(score[mandatory_idx])[::-1]
            selected_idx = mandatory_idx[order[:max_keep]]
        else:
            selected_list = mandatory_idx.tolist()
            remaining_pool = np.setdiff1d(pool_idx, mandatory_idx, assume_unique=False)
            if remaining_pool.size > 0:
                ordered_pool = remaining_pool[np.argsort(score[remaining_pool])[::-1]]
                selected_list.extend(ordered_pool[: max_keep - len(selected_list)].tolist())
            if len(selected_list) < max_keep:
                remaining_all = np.setdiff1d(np.arange(n, dtype=np.int64), np.asarray(selected_list, dtype=np.int64), assume_unique=False)
                if remaining_all.size > 0:
                    ordered_all = remaining_all[np.argsort(score[remaining_all])[::-1]]
                    selected_list.extend(ordered_all[: max_keep - len(selected_list)].tolist())
            selected_idx = np.unique(np.asarray(selected_list, dtype=np.int64))
            if selected_idx.size > max_keep:
                order = np.argsort(score[selected_idx])[::-1]
                selected_idx = selected_idx[order[:max_keep]]

        selected_idx = np.unique(selected_idx)
        selected_idx = selected_idx[np.argsort(score[selected_idx])[::-1]]

        out_df = df.iloc[selected_idx].copy()
        out_df["coarse_score"] = score[selected_idx]
        out_df["coarse_rank"] = np.arange(len(out_df), dtype=np.int64)
        if boundary_dist is not None and args.write_boundary_distance:
            out_df["boundary_distance"] = boundary_dist[selected_idx]
        if "label" not in out_df.columns:
            out_df["label"] = int(args.default_label)

        out_csv = output_dir / csv_path.name
        out_df.to_csv(out_csv, index=False)
        out_paths.append(out_csv)

        summary_rows.append(
            {
                "file": csv_path.name,
                "total_points": int(n),
                "candidate_points": int(len(out_df)),
                "candidate_ratio": float(len(out_df) / max(n, 1)),
                "coverage_seeds": int(coverage_seed_idx.size),
            }
        )
        print(
            f"{csv_path.name}: total={n}, candidates={len(out_df)}, ratio={len(out_df)/max(n,1):.4f}, "
            f"coverage={coverage_seed_idx.size}"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "prepare_summary.csv", index=False)

    out_paths_sorted = sorted(out_paths)
    if args.fixed_test_ply_dir:
        test_dir = Path(args.fixed_test_ply_dir)
        if not test_dir.is_dir():
            raise RuntimeError(f"fixed test ply dir not found: {test_dir}")
        test_stems = {p.stem for p in test_dir.glob("*.ply")}
        if not test_stems:
            raise RuntimeError(f"no .ply files found in fixed test dir: {test_dir}")

        train_files = [p for p in out_paths_sorted if p.stem not in test_stems]
        test_files = [p for p in out_paths_sorted if p.stem in test_stems]

        if not test_files:
            raise RuntimeError("fixed test split matched 0 files; please check naming consistency")
        if not train_files:
            raise RuntimeError("fixed test split consumed all files; no train files left")

        missing = sorted(test_stems - {p.stem for p in out_paths_sorted})
        if missing:
            print(f"[WARN] {len(missing)} test stems not found in prepared CSV set")
    else:
        rng = random.Random(args.split_seed)
        rng.shuffle(out_paths_sorted)
        split_idx = max(1, int(len(out_paths_sorted) * args.train_ratio))
        train_files = out_paths_sorted[:split_idx]
        test_files = out_paths_sorted[split_idx:] if split_idx < len(out_paths_sorted) else out_paths_sorted[-1:]

    (output_dir / "train_files.txt").write_text("".join(f"{p}\n" for p in train_files), encoding="utf-8")
    (output_dir / "test_files.txt").write_text("".join(f"{p}\n" for p in test_files), encoding="utf-8")
    (output_dir / "train_names.txt").write_text("".join(f"{p.stem}\n" for p in train_files), encoding="utf-8")
    (output_dir / "test_names.txt").write_text("".join(f"{p.stem}\n" for p in test_files), encoding="utf-8")

    print(f"Saved candidates to {output_dir}")
    print(f"Saved summary to {output_dir / 'prepare_summary.csv'}")
    print(f"Saved split manifests: train={len(train_files)}, test={len(test_files)}")


if __name__ == "__main__":
    main()